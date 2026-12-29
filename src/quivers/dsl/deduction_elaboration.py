"""Elaborate ``deduction`` declarations into kernel computations.

A weighted deductive system is a closed data family of items, a
computation enumerating its derivations, and a pair of handlers
aggregating them. The family declares one nullary constructor per atom
and one constructor per applied symbol the rules and lexicon mention,
with a slot typed ``Int`` where the system uses it as a position and
``Item`` otherwise. Rules become branches of a recursive computation
that performs ``choose`` on the deduction's ``Search`` instance to pick
an axiom or a rule, derives each premise by recursion, matches the
derived item against the premise pattern by ``case`` analysis (a shared
pattern variable is checked by the family's structural equality
computation), instantiates the conclusion, and adds the rule's weight
on the deduction's ``Weight[K]`` instance, where ``K`` is the carrier of
the declared semiring. A failed match performs an empty choice, which
the search handler answers by resuming nobody.

The entry computation handles the ``Weight`` instance with a collecting
handler and the ``Search`` instance with a handler that resumes once per
alternative and combines the shots by the semiring's addition, so the
answer is the semiring sum over derivations of the goal of the product
of the weights along each: the inside weight of the goal. Learned
weights are read through the module's ``params`` instance of ``Param``,
under names the classic engine keys its parameters by, so a program
that calls the deduction and scores its answer leaves ``params`` in its
row for the run to serve.

A system whose rules all relate ``span`` items enumerates by span: the
derivation of ``span(i, j, ...)`` chooses split positions for the
premise positions the conclusion leaves free and derives each premise
over its own smaller span, so the search is bounded by the sentence.
Unary rules, which keep the span, extend a derived item in chains; when
a chain could revisit an item, the chain carries the items it visited,
a bound limits how often it may revisit one, and the entry raises the
bound until the goal's weight settles within the declared
``tolerance``, as the chart's Kleene-star aggregation settles. The
``depth`` option bounds the constructor depth of every rule's
conclusion category, as the agenda engine's side condition does, and
never the number of rules a derivation applies. A system with a lexicon whose items are not all
spans, such as a multiple context-free grammar, derives an item from its
head symbol and the positions of its yield, read in pairs as the
components the item covers, when its rules are linear (each conclusion
component a concatenation of premise components, so a rule with several
premises derives each over fewer tokens), every item has a head, and
neither its unary rules nor its rules among items without positions form
a cycle. Every other system iterates a finite weighted chart: one without a
lexicon takes its axioms and their weights as input, and one whose
derivations no search bounds reads its axioms off the sentence through
its lexicon. Each round adds the axioms to the rule contributions from the
preceding chart, until the chart settles. Constructor depth does not
impose a proof-height limit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import math
from typing import TYPE_CHECKING, Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._models import QiecModel

from quivers.dsl._schema_prefix import (
    _SchemaPrefix,
    _ground_schema_prefix,
    _schema_prefix_option,
)
from quivers.dsl._reindexed_interpretations import (
    ReindexedSource,
    declare_index_maps,
    declare_reindexed_source,
    declares_reindexing,
    proof_selector,
)
from quivers.dsl._certificate_interpretations import certificate_leaves
from quivers.dsl._deduction_fact_fold import declare_fact_fold, elaborate_fact_fold
from quivers.dsl._deduction_chart import (
    ChartQuotient,
    declare_chart,
    declare_quotient,
    elaborate_chart,
    demanded_listings,
    fact_listings,
)
from quivers.dsl.deduction_data import variable_sorts
from quivers.dsl.deduction_interface import (
    FACT_QUERIES,
    WEIGHT_OPERATIONS,
    WEIGHT_SORT,
    WeightMonoid,
    deduction_member_name,
    vocabulary_refusal,
)
from quivers.dsl._deduction_normal_forms import (
    NORMAL_FORM,
    attach_normal_forms,
    elaborate_normal_form,
    normalized_types,
    reads_normal_forms,
)
from quivers.dsl._deduction_witness import (
    Query as WitnessQuery,
    elaborate_witness,
    first_reference,
    witness_queries,
    witness_signatures,
)
from quivers.dsl._deduction_outcomes import (
    LINEAR_CODE,
    LINEAR_PARSE,
    OUTCOME_CALLS,
    PACKED_BOOLEAN_CALLS,
    PROOF_CALLS,
    LinearGoalQuery,
    OutcomeKey,
    OutcomeQuery,
    declare_lexical_proofs,
    has_span_proofs,
    declare_outcome_key_types,
    declare_outcomes,
    elaborate_linear_goal,
    elaborate_outcomes,
    outcome_call_sites,
    register_linear_goal,
)

from quivers.dsl.ast_nodes import (
    BundleDecl,
    DeductionDecl,
    DefineDecl,
    ExprParser,
    LetExprCall,
    LetExprLiteral,
    LetExprNode,
    LetExprTuple,
    LetExprVar,
    LexiconEntry,
    LexiconCategoryFixed,
    LexiconCategoryRestricted,
    LexiconCategoryWildcard,
    MarginalizeStep,
    ObjectDecl,
    ObjectEffectApply,
    ObjectExpr,
    ObjectProduct,
    ObjectSlash,
    OptionEntry,
    OptionFlag,
    OptionName,
    OptionNumber,
    ProgramDecl,
    QiecComputationDecl,
    QiecInterpretationDecl,
    QiecIndexMapDecl,
    SchemaDecl,
    SequentRule,
    TypeEnumSet,
    TypeFreeResiduated,
    TypeName,
)
from quivers.dsl.ast_nodes.deduction_parts import (
    INT_FIELD,
    TEXT_FIELD,
    DataSlot,
    NatSlot,
)
from quivers.dsl.ast_nodes.lexical import SpecializedWeight
from quivers.dsl.compiler._options import (
    find_option,
    get_option_flag,
    get_option_float,
    get_option_name,
)
from quivers.dsl.compiler._deduction_positions import (
    BOUND_SYMBOL,
    misplaced_positions,
    position_slots,
)
from quivers.dsl.compiler._deduction_productions import (
    normalization_mode,
    production_groups,
)
from quivers.dsl.compiler._lexicon_files import load_lexicon_tsv
from quivers.dsl.compiler._deduction_presentation import (
    bind_deduction_guards,
    TERM_ITEM,
    DeductionPresentation,
    DeductionPresentationError,
    DeductionRule,
    category_term,
    deduction_presentation,
)
from quivers.qiec._deduction_guards import GuardScope
from quivers.qiec._deduction_witness import CERTIFICATE
from quivers.qiec._deduction_terms import DeductionTerms
from quivers.qiec._schematic_search import SchematicSorts, schematic_refusal
from quivers.qiec._slot_normal_forms import SlotNormalForms
from quivers.qiec.rules import (
    ComputedRuleWeight,
    Ground,
    Judgment,
    Rule,
    RulePresentation,
    RuleScope,
    evaluate_index,
    is_schematic,
    scope_width,
    schematic_variables,
    text_ground,
)
from quivers.stochastic.categories import (
    AtomicCategory,
    Category,
    CategorySystem,
    ModalCategory,
    ProductCategory,
    SlashCategory,
    UnitCategory,
)
from quivers.stochastic.productions import Production, ProductionGroup, ProductionKey
from quivers.stochastic.schema import (
    SCHEMA_REGISTRY,
    PatternBinarySchema,
    PatternUnarySchema,
    RuleSchema,
)
from quivers.core.algebras import BOOLEAN, LOG_PROB
from quivers.core.laws import DISTRIBUTIVE, ZERO_ANNIHILATES, ZERO_SUM_FREE, Law
from quivers.qiec.canonical import LOG_WEIGHT, tensor_type
from quivers.qiec.foreign import (
    LexicalField,
    PRODUCT_LAWS,
    SUM_LAWS,
    DeductionLinearGoal,
    KernelSemiring,
    KernelValue,
    MissingLaw,
    SemiringProduct,
    SemiringSum,
    Settlement,
)
from quivers.qiec.contracts import ParameterId
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import (
    ArgumentDef,
    EMPTY_ROW,
    EffectDef,
    EffectRef,
    EffectRequest,
    EffectRow,
    HandlerClauseDef,
    HandlerDef,
    OperationDef,
    ResumptionGrade,
    SiteProvenance,
    instantiate_effect,
)
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    EffectId,
    FamilyId,
    HandlerId,
    OperationId,
    StaticScopeId,
)
from quivers.qiec.kinds import NAT, TEXT, BinderDepths
from quivers.qiec.module import (
    NamedComputation,
    NamedEffectInstance,
    _first_handled_call,
)
from quivers.qiec.checking import ComputationSignature, KernelError
from quivers.qiec.phrases import mention_static, phrase
from quivers.qiec.terms import (
    Bind,
    Call,
    Case,
    CaseBranch,
    CaseMotive,
    Computation,
    Comprehension,
    ConstructorValue,
    Gather,
    Handle,
    If,
    LiteralValue,
    Local,
    Perform,
    Projection,
    Reduction,
    ParameterName,
    Return,
    TensorValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    UNIT,
    IndexBinder,
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexSum,
    IndexTerm,
    IndexVariable,
    TypeApplication,
    TypeBinder,
    TypeExpr,
    TypeVariable,
    product_type,
    render_static,
    scalar_sort_type,
)
from quivers.qiec.axes import constructor_field_types
from quivers.dsl._signature_operations import SignatureOperations
from quivers.qiec.names import (
    PRELUDE,
    hidden_member_name,
    member_name,
    source_spelling,
    declaration_of,
)
from quivers.dsl.semirings.instances import (
    SemiringError,
    declared_instances,
    deduction_semiring,
)

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator

#: The module effect a deduction's search performs on: a choice among
#: the entries of a tensor, resumed once per entry by the search handler.
SEARCH_EFFECT = "Search"
#: The operation of that effect.
SEARCH_CHOOSE = "choose"
#: The module instance of ``Param`` every deduction reads its learned
#: weights through.
PARAMS_INSTANCE = "params"
#: The module effect a deduction's iteration stops on: its operation
#: carries the value, whether the stop certifies it, and the residual of
#: the last two iterates, and a settlement answers it.
SETTLE_EFFECT = "Settle"
#: The operation of that effect.
SETTLE_STOP = "stop"
#: What the elaborated computations rely on beyond their handlers: a
#: round of a chart evaluates the rule equations, which sums over
#: derivations by distributivity; a chart drops a contribution whose
#: weight is the zero, which loses no derivation of nonzero weight when
#: the zero annihilates and no nonzero weights sum to it.
DEDUCTION_LAWS: tuple[Law, ...] = (
    *SUM_LAWS,
    *PRODUCT_LAWS,
    DISTRIBUTIVE,
    ZERO_ANNIHILATES,
    ZERO_SUM_FREE,
)
#: The constructor name of the ``span`` items a lexicon injects.
SPAN = "span"
#: The computations of a deduction that read production weights, which
#: its weighted variant elaborates again over a table argument.
THREADED: tuple[str, ...] = ("axiom", "derive", "close", "inside", "converge", "run")

CHART_MEMBERS: tuple[str, ...] = ("run", "derive", "goals", "closure")
"""The members of a deduction that compute its chart."""
#: The constructor holding a canonically numbered bound variable of a
#: lexicon's logical forms.
BOUND = BOUND_SYMBOL


class _DataSort(dx.Model):
    """The sort of a slot that holds values of a declared data type.

    Parameters
    ----------
    key
        The data type's key in the deduction's description.
    """

    key: str


type Sort = Literal["int", "integer", "text", "item"] | _DataSort
"""A slot's sort: a position, an integer, a string, an item, or data."""

_SCALAR_SORTS: Mapping[str, Sort] = {INT_FIELD: "integer", TEXT_FIELD: "text"}
"""The sort of a slot that holds data without constructors, by its key."""


class _DataType(QiecModel):
    """A data type a deduction's item slots hold, as the kernel declares it.

    Parameters
    ----------
    key
        The type's key in the deduction's description.
    index
        Its position among the deduction's data types, which names the
        computations generated for it.
    type
        The applied family.
    constructors
        Each label with the family's constructor it names, in the
        family's declaration order.
    fields
        Each label's field types at the applied family.
    """

    key: str
    index: int
    type: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: tuple[tuple[str, ConstructorDecl], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    fields: tuple[tuple[str, tuple[TypeExpr, ...]], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )


class _Atom(dx.Model):
    """A declared atom in a pattern.

    Parameters
    ----------
    name
        The atom's name.
    """

    name: str


class _Wild(dx.Model):
    """A pattern variable.

    Parameters
    ----------
    name
        The variable's name.
    """

    name: str


class _Lit(dx.Model):
    """An integer literal in a pattern.

    Parameters
    ----------
    value
        The integer.
    """

    value: int


class _Offset(dx.Model):
    """A number variable plus a numeral, ``N + 1``, in a pattern.

    Matched against a number of at least ``offset`` it binds the variable
    to the number less ``offset``; built, it is the variable's number plus
    ``offset``.

    Parameters
    ----------
    variable
        The variable.
    offset
        The numeral added to it.
    """

    variable: str
    offset: int


class _Text(dx.Model):
    """A string in a pattern, matched by equality.

    Parameters
    ----------
    value
        The string.
    """

    value: str


class _Bound(dx.Model):
    """A bound variable of a logical form, by de Bruijn index.

    A binder's own slot holds index zero; an occurrence holds the number
    of binders between it and its own, so a closed term means the same
    under any binders and alpha-equivalent forms are equal.

    Parameters
    ----------
    index
        The variable's de Bruijn index.
    """

    index: int


class _Inst(ValueModel):
    """A term of a syntax instantiated at values, in a pattern.

    The variable holds the body of a scope with one variable per value, as
    a term in the context of the whole item; the pattern denotes the body
    with its variables replaced by the values, read under the ``depth``
    variables the item's scopes bind around it
    (`quivers.qiec.types.IndexInstantiation`).

    Parameters
    ----------
    variable
        The pattern variable holding the body.
    values
        One pattern per variable of the body, outermost first.
    parameters
        The label of the variable constructor of each value's type.
    depth
        The number of variables of each space bound around the occurrence.
    key
        The instantiation with its depth, ``A[t]^1`` say, which names its
        computed value among a rule's bindings and no variable spells.
    """

    variable: str
    values: tuple[Pattern, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    depth: BinderDepths
    key: str


class _App(ValueModel):
    """An applied constructor symbol in a pattern.

    Parameters
    ----------
    symbol
        The symbol.
    args
        The argument patterns.
    """

    symbol: str
    args: tuple[Pattern, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _check_arguments(self) -> None:
        """Require immutable, recursively typed pattern arguments.

        Raises
        ------
        TypeError
            If the arguments are not a tuple of pattern records.
        """
        if not isinstance(self.args, tuple) or not all(
            isinstance(arg, (_Atom, _Wild, _Lit, _Offset, _Text, _Bound, _Inst, _App))
            for arg in self.args
        ):
            raise TypeError("pattern arguments must be a tuple of pattern records")


type Pattern = _Atom | _Wild | _Lit | _Offset | _Text | _Bound | _Inst | _App


def ground_pattern(pattern: Pattern) -> LexicalField:
    """Read a closed lexicon pattern as the ground term a chart item holds.

    Parameters
    ----------
    pattern : Pattern
        A category or logical form of a lexicon entry.

    Returns
    -------
    LexicalField
        An atom's name, a literal's value, a string as `text_ground`
        writes it, a bound variable as ``(BOUND, index)``, or an
        application's symbol and arguments.

    Raises
    ------
    KernelError
        If the pattern holds a variable.
    """
    if isinstance(pattern, _Atom):
        return pattern.name
    if isinstance(pattern, _Lit):
        return pattern.value
    if isinstance(pattern, _Text):
        return text_ground(pattern.value)
    if isinstance(pattern, _App):
        return (pattern.symbol, *map(ground_pattern, pattern.args))
    if isinstance(pattern, _Bound):
        return (BOUND, pattern.index)
    raise KernelError("a lexical entry of a deduction must be closed", "qiec-lexicon")


class _Rule(QiecModel):
    """One rule of a deduction, with the patterns its presentation rule reads as.

    Parameters
    ----------
    presented
        The rule of the deduction's presentation and its options.
    premises
        The premise patterns, read from the presentation's judgments.
    conclusion
        The conclusion pattern, read likewise.
    views
        The pattern each view's image matches, read likewise.
    """

    presented: DeductionRule = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    premises: tuple[Pattern, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    views: tuple[Pattern, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    conclusion: Pattern = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def source(self) -> SequentRule:
        """The declaration.

        Returns
        -------
        SequentRule
            The rule as written.
        """
        return self.presented.source

    @property
    def learnable(self) -> bool:
        """Whether the rule reads a learned weight keyed by its bindings.

        Returns
        -------
        bool
            The option.
        """
        return self.presented.learnable

    @property
    def bounded(self) -> bool:
        """Whether that weight is bounded below one per firing.

        Returns
        -------
        bool
            The option.
        """
        return self.presented.bounded

    @property
    def weight_source(self) -> SpecializedWeight | None:
        """The base rule a rule a refinement inherits reads its weight from.

        Returns
        -------
        SpecializedWeight or None
            The base deduction's rule and the forgetful map, or ``None``
            for a rule reading its own weight.
        """
        return self.source.weight_source

    @property
    def reads_weight(self) -> bool:
        """Whether the rule reads a learned weight.

        Returns
        -------
        bool
            Whether it is learnable, has a parent, or reads a base rule's.
        """
        return (
            self.learnable or self.parent is not None or self.weight_source is not None
        )

    @property
    def parent(self) -> str | None:
        """The rule whose weight on the same bindings is added, if any.

        Returns
        -------
        str or None
            The parent's name.
        """
        return self.presented.parent

    @property
    def weight_member(self) -> str:
        """The member name of the learned weight the rule reads.

        Returns
        -------
        str
            ``family.F[a,b]`` for a rule reading a shared weight family,
            whose one weight every rule naming that family and index
            reads; else ``rule.<name>:``, which the rule's rendered
            bindings complete.
        """
        shared = self.presented.shared
        if shared is not None:
            return f"family.{shared}"
        return f"rule.{self.source.name}:"


class _Entry(QiecModel):
    """One expanded lexicon entry.

    Parameters
    ----------
    word
        The token the entry fires on.
    category
        The category pattern, ground.
    form
        The logical form pattern, ground, or ``None`` when the system
        carries no forms.
    learnable
        Whether the entry reads a learned weight of its own.
    families
        The shared weight families the entry also reads
        (`LexiconEntry.weights`), each one learned weight under the member
        ``family.<F>``.
    entry_name
        The optional local name used to assign a typed axiom operation.
    category_ground
        The source chart index of a fixed lexical production.
    """

    word: str
    category: Pattern = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    form: Pattern | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    learnable: bool
    families: tuple[str, ...] = ()
    entry_name: str = ""
    category_ground: Ground | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


class _Group(QiecModel):
    """The rules whose premises share one shape.

    Parameters
    ----------
    arity
        The number of premises.
    spans
        For a span-shaped system, the span each premise covers as a
        pair of normalized position names.
    splits
        The normalized position names beyond the conclusion's, which a
        derivation chooses.
    rules
        The rules with their indices.
    names
        For each rule index, its position variables' normalized names.
    """

    arity: int
    spans: tuple[tuple[str, str], ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    splits: tuple[str, ...]
    rules: list[tuple[int, _Rule]] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    names: dict[int, dict[str, str]] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class _Handlers(QiecModel):
    """The foreign handlers of one deduction.

    Parameters
    ----------
    search
        The ``Search`` handler, summing the shots in the semiring.
    collect
        The ``Weight`` handler, multiplying one derivation's weights.
    settle
        The ``Settle`` handler, answering a certified stop's value.
    """

    search: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    collect: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    settle: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class _System(QiecModel):
    """Everything the elaboration reads off one deduction.

    Parameters
    ----------
    decl
        The declaration.
    semiring
        The declared semiring.
    start
        The start symbol, if any.
    depth_cell
        Owned one-element cell.
        The declared derivation depth bound, if any.
    rules
        The rules in pattern form, read from the presentation.
    entries
        The expanded lexicon, empty for a system that takes its axioms
        as input.
    uses_forms_cell
        Owned one-element cell.
        Whether span items carry a logical form.
    symbols
        Every constructor symbol with its slot sorts, atoms included as
        symbols of no slots.
    bare
        The atoms used as items on their own, which cannot also be
        applied.
    span_shaped_cell
        Owned one-element cell.
        Whether every rule relates span items, so derivations may be
        enumerated by span.
    span_fuel_factor_cell
        Owned one-element cell.
        For a schema parser, the units of derivation fuel per sentence
        position.
    schema_categories_cell
        Owned one-element cell.
        For a schema parser, its finite category algebra.
    schema_words_cell
        Owned one-element cell.
        For a schema parser, its vocabulary.
    tolerance_cell
        Owned one-element cell.
        The declared convergence tolerance, zero without one.
    normalized_cell
        Owned one-element cell.
        Whether the weights of the productions sharing a left-hand side
        are normalized (``normalize=lhs``).
    groups_cell
        Owned one-element cell.
        For a normalized system, its production groups.
    table
        For a normalized system, the position of each production of a
        group of several in the table a program supplies.
    handlers_cell
        Owned one-element cell.
        The search, collection and settlement handlers, once declared.
    heads
        For a yield-directed system, the head symbols of its items, in
        the order its derivation numbers them.
    live
        For a yield-directed system, the indices of the rules that can
        fire: those without a premise that has no positions.
    closure
        The indices of the unary rules, which a span-shaped system
        applies in chains over one derived item.
    cyclic_cell
        Owned one-element cell.
        Whether a chain of unary rules may revisit an item, so a
        span-shaped search bounds how often a chain repeats an item and
        iterates that bound to convergence.
    family_cell
        Owned one-element cell.
        The item family, once declared.
    constructors
        The item family's constructors, by symbol.
    chain_family_cell
        Owned one-element cell.
        For a cyclic system, the family of the item chains the unary
        closure carries.
    chain_constructors
        The chain family's ``nil`` and ``cons`` constructors.
    choice_cell
        Owned one-element cell.
        The ``Search`` instance.
    weight_cell
        Owned one-element cell.
        The ``Weight`` instance.
    settle_cell
        Owned one-element cell.
        The ``Settle`` instance.
    presentation_cell
        Owned one-element cell.
        The deduction's rule presentation, which its rules are read from.
    unsearchable_cell
        Owned one-element cell.
        Why a lexical system's derivations cannot be searched for by span
        or by yield, so its chart computes them; ``None`` when they can.
    quotient_cell
        Owned one-element cell.
        The handlers that answer canonical items and premise members of a
        system taken modulo structural laws, once declared; ``None``
        otherwise.
    fresh_cell
        Owned one-element cell.
        The count of fresh locals minted so far.
    data
        The data types the item slots hold, by key.
    data_labels
        The key of the data type each data label is a constructor of.
    """

    decl: DeductionDecl = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    semiring: KernelSemiring = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    start: str | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    depth_cell: list[int | None] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    rules: list[_Rule] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    entries: list[_Entry] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    uses_forms_cell: list[bool] = dx.field(
        default_factory=lambda: [False], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    symbols: dict[str, list[Sort]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    bare: set[str] = dx.field(
        default_factory=set, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    span_shaped_cell: list[bool] = dx.field(
        default_factory=lambda: [False], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    span_fuel_factor_cell: list[int] = dx.field(
        default_factory=lambda: [0], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    schema_categories_cell: list[tuple[Pattern, ...]] = dx.field(
        default_factory=lambda: [()], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    schema_words_cell: list[tuple[str, ...]] = dx.field(
        default_factory=lambda: [()], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    tolerance_cell: list[float] = dx.field(
        default_factory=lambda: [0.0], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    normalized_cell: list[bool] = dx.field(
        default_factory=lambda: [False], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    groups_cell: list[tuple[ProductionGroup, ...]] = dx.field(
        default_factory=lambda: [()], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    table: dict[ProductionKey, int] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    handlers_cell: list[_Handlers | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    heads: list[str] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    live: list[int] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    closure: list[int] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    cyclic_cell: list[bool] = dx.field(
        default_factory=lambda: [False], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    family_cell: list[FamilyDecl | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    constructors: dict[str, ConstructorDecl] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    chain_family_cell: list[FamilyDecl | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    chain_constructors: dict[str, ConstructorDecl] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    choice_cell: list[NamedEffectInstance | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    weight_cell: list[NamedEffectInstance | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    settle_cell: list[NamedEffectInstance | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    presentation_cell: list[DeductionPresentation | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    unsearchable_cell: list[str | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    quotient_cell: list[ChartQuotient | None] = dx.field(
        default_factory=lambda: [None], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    fresh_cell: list[int] = dx.field(
        default_factory=lambda: [0], opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    data: dict[str, _DataType] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    data_labels: dict[str, str] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def data_of(self, type_: TypeExpr) -> _DataType | None:
        """The data type a type is, if it is one.

        Parameters
        ----------
        type_ : TypeExpr
            A field type.

        Returns
        -------
        _DataType or None
            The data type whose applied family is ``type_``, or ``None``
            for the item type and for integers.
        """
        return next((data for data in self.data.values() if data.type == type_), None)

    def term_constructors(self, type_: TypeExpr) -> dict[str, ConstructorDecl]:
        """The constructors of a term type, by label.

        Parameters
        ----------
        type_ : TypeExpr
            The item type or a data type.

        Returns
        -------
        dict[str, ConstructorDecl]
            The item family's constructors by symbol, or the data type's
            by label.
        """
        data = self.data_of(type_)
        if data is None:
            return self.constructors
        return dict(data.constructors)

    def field_layouts(self, type_: TypeExpr) -> tuple[tuple[TypeExpr, ...], ...]:
        """The distinct field type lists of a term type's constructors.

        Parameters
        ----------
        type_ : TypeExpr
            The item type or a data type.

        Returns
        -------
        tuple of tuple of TypeExpr
            Each list once, in the order the constructors first use it.
        """
        layouts: list[tuple[TypeExpr, ...]] = []
        for symbol in self.term_constructors(type_):
            layout = tuple(self.field_types(symbol))
            if layout not in layouts:
                layouts.append(layout)
        return tuple(layouts)

    def constructor_type(self, symbol: str) -> TypeApplication:
        """The type of the values a symbol builds.

        Parameters
        ----------
        symbol : str
            An item symbol or a data label.

        Returns
        -------
        TypeApplication
            The item type, or the data label's applied family.
        """
        key = self.data_labels.get(symbol)
        return self.item if key is None else self.data[key].type

    def constructor_decl(self, symbol: str) -> ConstructorDecl:
        """The kernel constructor of an item symbol or a data label.

        Parameters
        ----------
        symbol : str
            The symbol or label.

        Returns
        -------
        ConstructorDecl
            Its declaration.
        """
        key = self.data_labels.get(symbol)
        if key is None:
            return self.constructors[symbol]
        return dict(self.data[key].constructors)[symbol]

    def field_types(self, symbol: str) -> tuple[TypeExpr, ...]:
        """The field types of an item symbol or a data label.

        Parameters
        ----------
        symbol : str
            The symbol or label.

        Returns
        -------
        tuple of TypeExpr
            The fields' types, a data label's at its applied family.
        """
        key = self.data_labels.get(symbol)
        if key is None:
            return tuple(field.type for field in self.constructors[symbol].fields)
        return dict(self.data[key].fields)[symbol]

    @property
    def term_labels(self) -> tuple[tuple[str, ConstructorId], ...]:
        """Every label of the deduction's terms with the constructor it names.

        Returns
        -------
        tuple of tuple of str and ConstructorId
            The item family's constructors by symbol, then each data
            type's constructors by label.
        """
        return (
            *(
                (symbol, declaration.id)
                for symbol, declaration in self.constructors.items()
            ),
            *(
                (label, declaration.id)
                for data in self.data.values()
                for label, declaration in data.constructors
            ),
        )

    @property
    def data_label_types(self) -> tuple[tuple[str, TypeApplication], ...]:
        """The applied family each data label builds.

        Returns
        -------
        tuple of tuple of str and TypeApplication
            One entry per data label.
        """
        return tuple(
            (label, data.type)
            for data in self.data.values()
            for label, _ in data.constructors
        )

    def data_name(self, data: _DataType, suffix: str) -> str:
        """The name of a computation generated for one data type.

        Parameters
        ----------
        data : _DataType
            The data type.
        suffix : str
            What the computation is for.

        Returns
        -------
        str
            ``<deduction>.$Data<index>.<suffix>``.
        """
        return member_name(self.hidden(f"Data{data.index}"), suffix)

    def term_names(self, type_: TypeExpr, suffix: str) -> str:
        """The computation of a term type for a purpose: its rendering, say.

        Parameters
        ----------
        type_ : TypeExpr
            The item type or a data type.
        suffix : str
            ``"show"`` or ``"depth"``.

        Returns
        -------
        str
            The item computation's name for the item type, the data
            type's otherwise.
        """
        data = self.data_of(type_)
        return self.name(suffix) if data is None else self.data_name(data, suffix)

    @property
    def normal_forms(self) -> SlotNormalForms:
        """The item slots that read terms by normal form, and by what.

        Returns
        -------
        SlotNormalForms
            The presentation's record, which is false when no slot does.
        """
        presented = self.presentation_cell[0]
        assert presented is not None
        return presented.presentation.normal_forms

    @property
    def by_yield(self) -> bool:
        """Whether items are derived from their heads and yield positions.

        Returns
        -------
        bool
            ``True`` for a system with a lexicon whose rules do not all
            relate spans, such as a multiple context-free grammar.
        """
        return (
            bool(self.entries)
            and not self.span_shaped_cell[0]
            and self.unsearchable_cell[0] is None
        )

    @property
    def searched(self) -> bool:
        """Whether derivations are searched for, rather than computed by a chart.

        Returns
        -------
        bool
            ``True`` for a system with a lexicon whose derivations a
            search by span or by yield bounds; a system without a lexicon,
            or one whose derivations no search bounds, iterates a chart.
        """
        return (
            bool(self.entries)
            and self.unsearchable_cell[0] is None
            and self.chart_refusal() is None
        )

    @property
    def schematic(self) -> bool:
        """Whether a rule concludes with a variable no premise binds.

        Returns
        -------
        bool
            ``True`` when the deduction's items may hold metavariables, so
            that only its certificate queries run it.
        """
        presented = self.presentation_cell[0]
        return presented is not None and is_schematic(presented.presentation)

    def chart_refusal(self) -> str | None:
        """Why no chart runs the deduction, when none does.

        Returns
        -------
        str or None
            None when a chart or a search runs the deduction. A schematic
            rule concludes items that stand for infinitely many ground ones,
            and a rule that bounds its uses per derivation branch needs the
            budget a query supplies; either way only the certificate queries
            run the deduction, and the reason says which rule decides it.
        """
        presented = self.presentation_cell[0]
        if presented is None:
            return None
        if is_schematic(presented.presentation):
            return (
                f"{self.schematic_reason()}; a chart holds ground items, and a "
                "schematic rule concludes items that stand for infinitely many, "
                "so only its certificate queries and interpretations run it"
            )
        bounded = presented.budget_reason()
        if bounded is not None:
            return (
                f"{bounded}; a chart run supplies no budget, so only its "
                "certificate queries, which take one, run it"
            )
        return None

    def schematic_reason(self) -> str:
        """The first rule that makes the deduction schematic, in words.

        Returns
        -------
        str
            ``rule 'r' concludes with 'T', which no premise binds``.
        """
        presented = self.presentation_cell[0]
        assert presented is not None
        rule = next(
            rule for rule in presented.presentation.rules if schematic_variables(rule)
        )
        names = ", ".join(schematic_variables(rule))
        return f"rule {rule.name!r} concludes with {names!r}, which no premise binds"

    @property
    def closes(self) -> bool:
        """Whether derivations apply unary rules as chains over a derived item.

        Returns
        -------
        bool
            ``True`` for a span-shaped lexical system with a unary rule.
        """
        return (
            self.span_shaped_cell[0]
            and self.unsearchable_cell[0] is None
            and not self.schema_categories_cell[0]
            and bool(self.closure)
            and self.chart_refusal() is None
        )

    @property
    def chained(self) -> bool:
        """Whether the unary closure carries the chain of items it visited.

        Returns
        -------
        bool
            ``True`` when the closure may revisit an item.
        """
        return self.closes and self.cyclic_cell[0]

    @property
    def chain(self) -> TypeApplication:
        """The chain family applied.

        Returns
        -------
        TypeApplication
            The type of the item chains a cyclic closure carries.
        """
        assert self.chain_family_cell[0] is not None
        return TypeApplication(
            constructor=self.chain_family_cell[0].type_constructor, arguments=()
        )

    @property
    def carrier(self) -> TypeExpr:
        """The kernel type of the semiring's weights.

        Returns
        -------
        TypeExpr
            The kernel type the declared semiring's elements live in.
        """
        return self.semiring.carrier

    @property
    def item(self) -> TypeApplication:
        """The item family applied.

        Returns
        -------
        TypeApplication
            The type of every item.
        """
        assert self.family_cell[0] is not None
        return TypeApplication(
            constructor=self.family_cell[0].type_constructor, arguments=()
        )

    def name(self, suffix: str) -> str:
        """The name of a family, constructor or computation the deduction
        generates.

        Named by `deduction_member_name`: ``<deduction>.<suffix>`` for a
        member a program names, hidden (``<deduction>.$<suffix>``) for
        every other.

        Parameters
        ----------
        suffix : str
            What the declaration is for.

        Returns
        -------
        str
            The declaration's name.
        """
        return deduction_member_name(self.decl.name, suffix)

    def declared(self, name: str) -> str:
        """The name below the deduction of a name its source declares.

        A vocabulary symbol's item constructor and a selector's outcomes are
        named by what the source wrote.

        Parameters
        ----------
        name : str
            The declared name.

        Returns
        -------
        str
            ``<deduction>.<name>``.
        """
        return member_name(self.decl.name, name)

    def interface(self, name: str) -> str:
        """The name of a generated effect, instance or handler.

        These live in their own namespaces, which a vocabulary symbol never
        enters, and a runtime configuration names a handler to serve it
        (``Linear.query_linear_goal``), so they are named in the open.

        Parameters
        ----------
        name : str
            What the effect, instance or handler is for.

        Returns
        -------
        str
            ``<deduction>.<name>``.
        """
        return member_name(self.decl.name, name)

    def hidden(self, suffix: str) -> str:
        """The hidden name of a generated declaration, whatever its suffix.

        Parameters
        ----------
        suffix : str
            What the declaration is for.

        Returns
        -------
        str
            ``<deduction>.$<suffix>``.
        """
        return hidden_member_name(self.decl.name, suffix)

    def local(self, hint: str, type_: TypeExpr) -> Local:
        """A fresh local.

        Parameters
        ----------
        hint : str
            The name's stem.
        type_ : TypeExpr
            The local's type.

        Returns
        -------
        Local
            A local named uniquely within the deduction's computations.
        """
        self.fresh_cell[0] += 1
        return Local(name=f"{hint}_{self.fresh_cell[0]}", type=type_)


def _int(value: int) -> LiteralValue:
    """An ``Int`` literal.

    Parameters
    ----------
    value : int
        The integer.

    Returns
    -------
    LiteralValue
        The literal.
    """
    return LiteralValue(value=value, type=INT)


def _string(value: str) -> LiteralValue:
    """A ``String`` literal.

    Parameters
    ----------
    value : str
        The text.

    Returns
    -------
    LiteralValue
        The literal.
    """
    return LiteralValue(value=value, type=STRING)


def _pattern_variables(pattern: Pattern) -> list[str]:
    """The variables of a pattern in order of first occurrence.

    Parameters
    ----------
    pattern : Pattern
        The pattern.

    Returns
    -------
    list[str]
        The variable names, each once.
    """
    found: list[str] = []

    def visit(node: Pattern) -> None:
        """Collect one pattern's variables.

        Parameters
        ----------
        node : Pattern
            The pattern.
        """
        if isinstance(node, _Wild):
            if node.name not in found:
                found.append(node.name)
        elif isinstance(node, _Offset):
            if node.variable not in found:
                found.append(node.variable)
        elif isinstance(node, _Inst):
            if node.variable not in found:
                found.append(node.variable)
            for value in node.values:
                visit(value)
        elif isinstance(node, _App):
            for argument in node.args:
                visit(argument)

    visit(pattern)
    return found


def _abstraction_indices(pattern: _Inst) -> tuple[Pattern, ...] | None:
    """The indices of the variables an abstraction names, when it is one.

    Parameters
    ----------
    pattern : _Inst
        The instantiation.

    Returns
    -------
    tuple of Pattern or None
        The index of each value's variable, outermost first, when every
        value is a variable term of its parameter's type and no two are
        written alike (`quivers.qiec.rules.abstraction_indices`); else
        ``None``.
    """
    indices: list[Pattern] = []
    seen: list[Pattern] = []
    for value, label in zip(pattern.values, pattern.parameters, strict=True):
        if not (
            isinstance(value, _App)
            and value.symbol == label
            and len(value.args) == 1
            and value not in seen
        ):
            return None
        seen.append(value)
        indices.append(value.args[0])
    return tuple(indices)


def _is_span(pattern: Pattern) -> bool:
    """Whether a pattern is a span with variable positions.

    Parameters
    ----------
    pattern : Pattern
        The pattern.

    Returns
    -------
    bool
        ``True`` for ``span(I, J, ...)`` with ``I`` and ``J`` variables.
    """
    return (
        isinstance(pattern, _App)
        and pattern.symbol == SPAN
        and len(pattern.args) >= 3
        and isinstance(pattern.args[0], _Wild)
        and isinstance(pattern.args[1], _Wild)
    )


def _data_sort(key: str) -> Sort:
    """The sort of a slot the data inference resolved.

    Parameters
    ----------
    key : str
        ``"Int"``, ``"String"`` or a data type's key.

    Returns
    -------
    Sort
        ``"integer"`` for an integer, ``"text"`` for a string, the data
        sort otherwise.
    """
    return _SCALAR_SORTS[key] if key in _SCALAR_SORTS else _DataSort(key=key)


def _attach_deduction_guards(elaborator: _Elaborator, system: _System) -> None:
    """Finish conditions on an existing checked pattern system."""
    prepared = system.presentation_cell[0]
    family = system.family_cell[0]
    assert prepared is not None and family is not None
    try:
        bound = bind_deduction_guards(
            prepared,
            elaborator._deduction_guard_bodies,
            GuardScope(
                item_family=family,
                item_constructors=tuple(system.constructors.values()),
                term_labels=system.term_labels,
                data_label_types=system.data_label_types,
                families=tuple(elaborator.registry.families.values()),
                constructors=tuple(elaborator.registry.constructors.values()),
            ),
            elaborator._abstract_guard_callees,
            {body.id: body for body in elaborator._guard_callee_bodies.values()},
        )
    except DeductionPresentationError as refusal:
        elaborator._fail(refusal, str(refusal), code="qiec-program")
    if bound is prepared:
        return
    system.presentation_cell[0] = bound
    system.rules[:] = [
        rule.with_(presented=item)
        for rule, item in zip(system.rules, bound.rules, strict=True)
    ]


def _rule_positions(system: _System, rule: _Rule) -> list[str]:
    """The variables a rule uses at chart positions, in first-occurrence order.

    An item's position slots hold them; a data value holds none.

    Parameters
    ----------
    system : _System
        The system, whose slot sorts are inferred.
    rule : _Rule
        The rule.

    Returns
    -------
    list[str]
        The names.
    """
    found: list[str] = []

    def walk(pattern: Pattern) -> None:
        """Collect the integer-slot variables of one pattern.

        Parameters
        ----------
        pattern : Pattern
            The pattern.
        """
        if not isinstance(pattern, _App) or pattern.symbol in system.data_labels:
            return
        sorts = system.symbols[pattern.symbol]
        for position, argument in enumerate(pattern.args):
            if isinstance(argument, _Wild):
                if sorts[position] == "int" and argument.name not in found:
                    found.append(argument.name)
            elif isinstance(argument, _Offset):
                if argument.variable not in found:
                    found.append(argument.variable)
            else:
                walk(argument)

    for pattern in (*rule.premises, rule.conclusion):
        walk(pattern)
    return found


#: A position in a rule's yield: a position variable's name or a literal.
type _Node = str | int
#: How a rule's conclusion yield is built from its premises' components:
#: for each conclusion component, the positions from its start to its end
#: through the premise components it concatenates; and the position
#: variables only an empty premise component mentions.
type _YieldPlan = tuple[tuple[tuple[_Node, ...], ...], tuple[str, ...]]


def _components(system: _System, pattern: Pattern) -> list[tuple[_Node, _Node]] | str:
    """The yield components of an item pattern: its position slots in pairs.

    Parameters
    ----------
    system : _System
        The system, whose slot sorts are inferred.
    pattern : Pattern
        A rule's premise or conclusion.

    Returns
    -------
    list[tuple[_Node, _Node]] | str
        Each component's start and end, or the reason the pattern has no
        such components.
    """
    if not isinstance(pattern, _App):
        return "is not an item with a head symbol and positions"
    slots = [
        index
        for index, sort in enumerate(system.symbols[pattern.symbol])
        if sort == "int"
    ]
    if not slots or len(slots) % 2:
        return (
            f"is headed by {pattern.symbol!r}, whose {len(slots)} position slots "
            "do not pair into components"
        )
    nodes: list[_Node] = []
    for slot in slots:
        argument = pattern.args[slot]
        if isinstance(argument, _Wild):
            nodes.append(argument.name)
        elif isinstance(argument, _Lit):
            nodes.append(argument.value)
        elif isinstance(argument, _Offset):
            return (
                f"fills a position slot of {pattern.symbol!r} with the sum "
                f"`{argument.variable} + {argument.offset}`"
            )
        else:
            return f"fills a position slot of {pattern.symbol!r} with a term"
    return [(nodes[index], nodes[index + 1]) for index in range(0, len(nodes), 2)]


def _reads_chart_spans(system: _System) -> bool:
    """Whether the system's ``span`` symbol is the chart item.

    The engine reads ``span(i, j, category)``, with a logical form after
    the category when entries carry one, as the item that covers the
    tokens from ``i`` to ``j``. A ``span`` declared with any other slots,
    or declared and never applied, is an ordinary symbol, which the
    engine does not read by position. A lexicon makes ``span`` the chart
    item, so a derivation by spans or by yield always reads it.

    Parameters
    ----------
    system : _System
        The system, whose slot sorts are inferred.

    Returns
    -------
    bool
        ``True`` when ``span`` has two ``Int`` slots and an ``Item`` slot
        first.
    """
    return system.symbols.get(SPAN, [])[:3] == ["int", "int", "item"]


def _has_positions(system: _System, pattern: Pattern) -> bool:
    """Whether an item pattern has a position slot.

    Parameters
    ----------
    system : _System
        The system, whose slot sorts are inferred.
    pattern : Pattern
        A rule's premise or conclusion.

    Returns
    -------
    bool
        ``True`` for an applied symbol with an ``Int`` slot.
    """
    return isinstance(pattern, _App) and "int" in system.symbols[pattern.symbol]


def _unbounded_span_search(system: _System) -> str | None:
    """Why the search by spans cannot bound a span-shaped system, if it cannot.

    The search derives an item over a span from premises over smaller
    spans; a premise over the conclusion's whole span beside other
    premises would be derived over the span being derived.

    Parameters
    ----------
    system : _System
        A system whose rules all relate span items.

    Returns
    -------
    str or None
        The first such rule, or ``None`` when every derivation shrinks.
    """
    for rule in system.rules:
        conclusion = rule.conclusion
        assert isinstance(conclusion, _App)
        whole = (conclusion.args[0], conclusion.args[1])
        if len(rule.premises) > 1 and any(
            isinstance(premise, _App) and (premise.args[0], premise.args[1]) == whole
            for premise in rule.premises
        ):
            return (
                f"rule {rule.source.name!r} has a premise over its conclusion's "
                "whole span beside other premises, which the search by spans "
                "would derive over the span it is deriving"
            )
    return None


def _growing_rule(system: _System) -> _Rule | None:
    """A unary rule that derives infinitely many items from a word, if any.

    A rule whose every conclusion is again its premise, with a variable
    standing for a larger term each time, never stops. The check is sound
    and incomplete: it reads one rule at a time, and only where a lexicon
    entry starts it and no guard may stop it.

    Parameters
    ----------
    system : _System
        A system whose rules all relate span items.

    Returns
    -------
    _Rule or None
        The first such rule, ``None`` when none is found or the deduction
        bounds the depth of its items.
    """
    if system.depth_cell[0] is not None:
        return None
    for index in system.closure:
        rule = system.rules[index]
        (premise,) = rule.premises
        bound: dict[str, Pattern] = {}
        if (
            not rule.views
            and all(option.key != "guard" for option in rule.source.options)
            and _matches(premise, rule.conclusion, bound)
            and any(
                isinstance(term, _App) and _holds_variable(term, name)
                for name, term in bound.items()
            )
            and any(
                _unifiable(premise, _entry_item(system, entry))
                for entry in system.entries
            )
        ):
            return rule
    return None


def _entry_item(system: _System, entry: _Entry) -> Pattern:
    """The span a lexicon entry yields, at any position.

    Parameters
    ----------
    system : _System
        The system.
    entry : _Entry
        One of its entries.

    Returns
    -------
    Pattern
        ``span(I, J, category)``, with the entry's form when spans carry one.
    """
    held: tuple[Pattern, ...] = (entry.category,)
    if system.uses_forms_cell[0]:
        assert entry.form is not None
        held = (entry.category, entry.form)
    return _App(symbol=SPAN, args=(_Wild(name="I"), _Wild(name="J"), *held))


def _matches(general: Pattern, special: Pattern, bound: dict[str, Pattern]) -> bool:
    """Whether every instance of one pattern is an instance of another.

    Parameters
    ----------
    general : Pattern
        The pattern whose variables are bound.
    special : Pattern
        The pattern they are bound to parts of.
    bound : dict of str to Pattern
        The bindings, extended here.

    Returns
    -------
    bool
        ``True`` only when some substitution of ``general`` gives ``special``.
    """
    pending = [(general, special)]
    while pending:
        left, right = pending.pop()
        if isinstance(left, _Wild):
            if bound.setdefault(left.name, right) != right:
                return False
        elif isinstance(left, _App) and isinstance(right, _App):
            if left.symbol != right.symbol or len(left.args) != len(right.args):
                return False
            pending.extend(zip(left.args, right.args, strict=True))
        elif left != right or not isinstance(left, _Atom | _Lit | _Text):
            return False
    return True


def _holds_variable(pattern: Pattern, name: str) -> bool:
    """Whether a pattern has a variable outside every binder's body.

    Parameters
    ----------
    pattern : Pattern
        The pattern.
    name : str
        The variable.

    Returns
    -------
    bool
        ``True`` when the variable stands in it under applied symbols alone.
    """
    pending = [pattern]
    while pending:
        part = pending.pop()
        if isinstance(part, _Wild):
            if part.name == name:
                return True
        elif isinstance(part, _App):
            pending.extend(part.args)
    return False


def _head(pattern: Pattern) -> str:
    """The head symbol of an item pattern.

    Parameters
    ----------
    pattern : Pattern
        An applied symbol or an atom.

    Returns
    -------
    str
        Its symbol or the atom's name.
    """
    if isinstance(pattern, _App):
        return pattern.symbol
    assert isinstance(pattern, _Atom)
    return pattern.name


def _yield_plan(system: _System, rule: _Rule) -> _YieldPlan | str:
    """Read how a rule concatenates its premises' components into its conclusion's.

    A rule is linear when each component of its conclusion is the
    concatenation of premise components, start to end, and every
    non-empty premise component is used exactly once: the multiple
    context-free reading, under which an item's yield is the tokens its
    components cover and a rule rearranges its premises' yields without
    copying or dropping any.

    Parameters
    ----------
    system : _System
        The system, whose slot sorts are inferred.
    rule : _Rule
        The rule.

    Returns
    -------
    _YieldPlan | str
        The plan, or why the rule is not linear.
    """
    conclusion = _components(system, rule.conclusion)
    if isinstance(conclusion, str):
        return f"its conclusion {conclusion}"
    edges: list[tuple[_Node, _Node]] = []
    mentioned: list[str] = []
    for position, premise in enumerate(rule.premises):
        components = _components(system, premise)
        if isinstance(components, str):
            return f"its premise {position + 1} {components}"
        for start, end in components:
            for node in (start, end):
                if isinstance(node, str) and node not in mentioned:
                    mentioned.append(node)
            if start != end:
                edges.append((start, end))
    leaving: dict[_Node, list[int]] = {}
    for index, (start, _end) in enumerate(edges):
        leaving.setdefault(start, []).append(index)
    for node, indices in leaving.items():
        if len(indices) > 1:
            return f"two premise components start at {node!r}, so they overlap"
    used: set[int] = set()
    paths: list[tuple[_Node, ...]] = []
    for start, end in conclusion:
        path: list[_Node] = [start]
        current = start
        while current != end:
            following = [
                index for index in leaving.get(current, []) if index not in used
            ]
            if not following:
                return (
                    f"its conclusion's component ({start}, {end}) is not a "
                    "concatenation of premise components"
                )
            used.add(following[0])
            current = edges[following[0]][1]
            path.append(current)
        paths.append(tuple(path))
    if len(used) != len(edges):
        start, end = next(edge for index, edge in enumerate(edges) if index not in used)
        return (
            f"its premise component ({start}, {end}) is not part of the "
            "conclusion's yield"
        )
    on_paths = {node for path in paths for node in path}
    loose = tuple(name for name in mentioned if name not in on_paths)
    return tuple(paths), loose


def _unifiable(left: Pattern, right: Pattern) -> bool:
    """Whether two patterns, their variables apart, have a common instance.

    Parameters
    ----------
    left : Pattern
        A pattern whose variables are its own.
    right : Pattern
        A pattern whose variables are its own.

    Returns
    -------
    bool
        ``True`` when some substitution makes the two equal.
    """
    bindings: dict[tuple[int, str], tuple[int, Pattern]] = {}

    def resolve(side: int, pattern: Pattern) -> tuple[int, Pattern]:
        """Follow a variable's binding to its value.

        Parameters
        ----------
        side : int
            Which pattern the variable belongs to.
        pattern : Pattern
            The pattern.

        Returns
        -------
        tuple[int, Pattern]
            The side and pattern the variable stands for.
        """
        while isinstance(pattern, _Wild) and (side, pattern.name) in bindings:
            side, pattern = bindings[(side, pattern.name)]
        return side, pattern

    def unify(one: tuple[int, Pattern], two: tuple[int, Pattern]) -> bool:
        """Unify two sided patterns, extending the bindings.

        Parameters
        ----------
        one : tuple[int, Pattern]
            A side and its pattern.
        two : tuple[int, Pattern]
            A side and its pattern.

        Returns
        -------
        bool
            Whether they unify.
        """
        side_a, a = resolve(*one)
        side_b, b = resolve(*two)
        if isinstance(a, _Wild):
            if not (isinstance(b, _Wild) and (side_a, a.name) == (side_b, b.name)):
                bindings[(side_a, a.name)] = (side_b, b)
            return True
        if isinstance(b, _Wild):
            bindings[(side_b, b.name)] = (side_a, a)
            return True
        if isinstance(a, _Inst) or isinstance(b, _Inst):
            # An instantiation stands for the terms substitution computes,
            # whose head no pattern fixes: it may meet any pattern.
            return True
        if isinstance(a, _Offset) or isinstance(b, _Offset):
            # A sum stands for every number from its offset up; it meets a
            # literal it does not exceed and any other number pattern.
            literal = a if isinstance(a, _Lit) else b if isinstance(b, _Lit) else None
            offset = a if isinstance(a, _Offset) else b
            assert isinstance(offset, _Offset)
            return literal is None or literal.value >= offset.offset
        if isinstance(a, _App) and isinstance(b, _App):
            return (
                a.symbol == b.symbol
                and len(a.args) == len(b.args)
                and all(
                    unify((side_a, x), (side_b, y))
                    for x, y in zip(a.args, b.args, strict=True)
                )
            )
        return a == b

    return unify((0, left), (1, right))


def _may_cycle(system: _System) -> bool:
    """Whether a chain of the system's unary rules may revisit an item.

    One unary rule can follow another when the first's conclusion and
    the second's premise have a common instance; a chain revisits an
    item only if this follows-graph over the unary rules has a cycle.
    The test is conservative: a cycle in the graph is necessary for a
    revisit, not sufficient.

    Parameters
    ----------
    system : _System
        The system.

    Returns
    -------
    bool
        ``False`` only when no chain of unary rules can revisit an item.
    """
    unary = [system.rules[index] for index in system.closure]
    follows = {
        position: [
            target
            for target, after in enumerate(unary)
            if _unifiable(rule.conclusion, after.premises[0])
        ]
        for position, rule in enumerate(unary)
    }
    finished: set[int] = set()
    active: set[int] = set()

    def reaches_cycle(node: int) -> bool:
        """Whether a cycle is reachable from a rule.

        Parameters
        ----------
        node : int
            The rule's position among the unary rules.

        Returns
        -------
        bool
            ``True`` when the depth-first walk meets a rule on its path.
        """
        if node in active:
            return True
        if node in finished:
            return False
        active.add(node)
        found = any(reaches_cycle(target) for target in follows[node])
        active.discard(node)
        finished.add(node)
        return found

    return any(reaches_cycle(node) for node in follows)


def _heads_cycle(follows: Mapping[str, set[str]]) -> bool:
    """Whether a graph over head symbols has a cycle.

    Parameters
    ----------
    follows : Mapping[str, set[str]]
        Each head's successors.

    Returns
    -------
    bool
        ``True`` when a walk from some head meets a head on its path.
    """
    finished: set[str] = set()
    for root in follows:
        if root in finished:
            continue
        on_path: set[str] = {root}
        stack: list[tuple[str, list[str]]] = [(root, sorted(follows.get(root, ())))]
        while stack:
            node, pending = stack[-1]
            if not pending:
                stack.pop()
                on_path.discard(node)
                finished.add(node)
                continue
            target = pending.pop()
            if target in on_path:
                return True
            if target not in finished:
                on_path.add(target)
                stack.append((target, sorted(follows.get(target, ()))))
    return False


def _weighted_deductions(statements: tuple[object, ...]) -> frozenset[str]:
    """The deductions a program parses with production probabilities.

    Parameters
    ----------
    statements : tuple[object, ...]
        The module's statements.

    Returns
    -------
    frozenset[str]
        The name of every deduction some program's
        ``let x = parse(D, input, ..., ("A", p), ...)`` names, including
        bindings inside marginalization scopes.
    """
    names: set[str] = set()
    for statement in statements:
        if not isinstance(statement, ProgramDecl):
            continue
        pending = list(statement.draws)
        while pending:
            step = pending.pop()
            if isinstance(step, MarginalizeStep):
                pending.extend(step.scope)
            value = getattr(step, "value", None)
            if (
                isinstance(value, LetExprCall)
                and not value.arg_names
                and (
                    value.func == "parse"
                    or value.func in OUTCOME_CALLS
                    or value.func in PACKED_BOOLEAN_CALLS
                )
                and value.args
                and isinstance(value.args[0], LetExprVar)
                and any(isinstance(argument, LetExprTuple) for argument in value.args)
            ):
                names.add(value.args[0].name)
    return frozenset(names)


def _longest_unary_chain(
    unary_rules: tuple[tuple[int, ...], ...],
    n_categories: int,
) -> int | None:
    """The number of rules in the longest chain of unary rules.

    The reference machine enumerates a schema parser's derivation
    trees one by one, so every tree must be finite: the unary rules,
    each deriving one category from another over the same span, must
    not cycle. The classic chart sums a cycle's series in closed form,
    which tree enumeration cannot reproduce.

    Parameters
    ----------
    unary_rules : tuple[tuple[int, ...], ...]
        The unary rules as ``(result, premise)`` category indices.
    n_categories : int
        The number of categories.

    Returns
    -------
    int | None
        The longest chain's length in rules (``0`` without unary
        rules), or ``None`` when the unary rules cycle.
    """
    successors: list[list[int]] = [[] for _ in range(n_categories)]
    for result, premise in unary_rules:
        successors[premise].append(result)
    longest: dict[int, int] = {}
    # Depth-first search with an explicit stack: grey nodes are on
    # the current path, so meeting one again closes a cycle.
    grey: set[int] = set()
    for root in range(n_categories):
        if root in longest:
            continue
        stack: list[tuple[int, int]] = [(root, 0)]
        grey.add(root)
        while stack:
            node, position = stack[-1]
            if position < len(successors[node]):
                stack[-1] = (node, position + 1)
                successor = successors[node][position]
                if successor in grey:
                    return None
                if successor not in longest:
                    grey.add(successor)
                    stack.append((successor, 0))
                continue
            stack.pop()
            grey.discard(node)
            longest[node] = max(
                (1 + longest[successor] for successor in successors[node]),
                default=0,
            )
    return max(longest.values(), default=0)


class _DeductionElaboration:
    """Deduction elaboration, mixed into the QIEC elaborator.

    The declaration pass runs once the module's own families, effects,
    and instances are declared and registered, so a deduction's item
    family and instances join the registry; the computation pass runs
    after the module's handlers are registered and before programs are
    elaborated, so a program body can call a deduction's entry.
    """

    def _declare_deduction_declarations(
        self: _Elaborator, *, defer_guards: bool = False
    ) -> None:
        """Declare each deduction's item family, effect, and instances.

        Parameters
        ----------
        defer_guards
            Declare the generated item families before checking guards
            that reference their constructor values.

        Raises
        ------
        QiecDiagnosticError
            If a deduction declares an unknown semiring, an option
            outside the elaboration, or a rule the pattern language does
            not cover.
        """
        self._deductions: dict[str, _System] = {}
        self._outcome_queries: dict[str, OutcomeQuery] = {}
        self._witness_queries: dict[str, tuple[WitnessQuery, ...]] = {}
        self._boolean_outcome_queries: dict[str, OutcomeQuery] = {}
        self._linear_goal_queries: dict[str, LinearGoalQuery] = {}
        self._proof_queries: dict[str, OutcomeQuery] = {}
        self._lexical_proofs: dict[str, RulePresentation] = {}
        # The first interpretation folding a deduction's finite
        # certificates, by deduction, and every such interpretation by name.
        self._certificate_interpretations: dict[str, QiecInterpretationDecl] = {}
        self._certificate_folds: set[str] = set()
        self._reindexed_sources: dict[str, ReindexedSource] = {}
        self._reindexed_queries: dict[tuple[str, str], OutcomeQuery] = {}
        self._outcome_keys: dict[tuple[str, str], OutcomeKey] = {}
        # A deduction generic over a semiring theory runs in no instance;
        # its charts are computed in the free instance and specialized.
        declarations = [
            statement
            for statement in self.source.syntax.statements
            if isinstance(statement, DeductionDecl)
            and not (statement.semiring is not None and statement.semiring.theory)
        ]
        self._schema_unary_chain: dict[str, int] = {}
        self._schema_prefixes: dict[str, _SchemaPrefix] = {}
        schema_parsers = self._schema_parser_declarations()
        declarations.extend(declaration for declaration, _ in schema_parsers)
        if not declarations:
            declare_index_maps(self)
            return
        calls = outcome_call_sites(self)
        linear_calls = {
            call.args[0].name: call
            for call in calls
            if call.func == LINEAR_PARSE and isinstance(call.args[0], LetExprVar)
        }
        outcome_calls = {
            call.args[0].name: call
            for call in calls
            if call.func in OUTCOME_CALLS - PROOF_CALLS
            and isinstance(call.args[0], LetExprVar)
        }
        proof_calls = {
            call.args[0].name: call
            for call in calls
            if call.func in PROOF_CALLS
            and isinstance(call.args[0], LetExprVar)
            and proof_selector(call) is None
        }
        boolean_calls = {
            call.args[0].name: call
            for call in calls
            if call.func in PACKED_BOOLEAN_CALLS
            and isinstance(call.args[0], LetExprVar)
        }
        interpretations: dict[str, list[QiecInterpretationDecl]] = {}
        for statement in self.source.syntax.statements:
            if isinstance(statement, QiecInterpretationDecl):
                interpretations.setdefault(statement.deduction, []).append(statement)
        map_sort_names = {
            sort.name
            for statement in self.source.syntax.statements
            if isinstance(statement, QiecIndexMapDecl)
            for sort in (statement.source, statement.target)
        }
        self._declare_deduction_effects()
        self._program_instance(PARAMS_INSTANCE, "Param")
        prepared = {}
        if defer_guards:
            # The existing pattern reader determines the exact nominal Item
            # family. Complete those declarations before checking guard code.
            for declaration in declarations:
                system = self._read_deduction(declaration, defer_guards=True)
                self._declare_item_family(system)
                prepared[declaration.name] = system
            self._declare_deduction_guard_operations()
        for declaration in declarations:
            if defer_guards:
                system = prepared[declaration.name]
                _attach_deduction_guards(self, system)
            else:
                system = self._read_deduction(declaration)
            presented = system.presentation_cell[0]
            assert presented is not None
            if presented.presentation.conditions:
                guarded_queries = (
                    linear_calls.get(declaration.name),
                    boolean_calls.get(declaration.name),
                )
                for guarded in guarded_queries:
                    if guarded is not None:
                        self._fail(
                            guarded,
                            "this deduction query requires unconditional rules; "
                            "use checked scalar parse, item outcomes, or proof queries with guards",
                            code="qiec-deduction-rule-guard",
                        )
            if system.normal_forms:
                for listed in (
                    linear_calls.get(declaration.name),
                    boolean_calls.get(declaration.name),
                    outcome_calls.get(declaration.name),
                    proof_calls.get(declaration.name),
                ):
                    if listed is not None:
                        self._fail(
                            listed,
                            "this query lists the derivations of items as their "
                            "rules build them, and item constructor "
                            f"{system.normal_forms.normalized[0]!r} reads its terms "
                            "by normal form; use `parse`, the queries over facts, "
                            "or certificates",
                            code="qiec-program",
                        )
            if any(item[0] is declaration for item in schema_parsers):
                # A schema parser's ``depth`` bounds its category algebra,
                # not its derivation. A root-to-leaf path of a tree over a
                # sentence of length L visits at most L spans, at most L - 1
                # binary rules, and at most one chain of unary rules per
                # span, so L times one more than the longest chain units of
                # fuel reach every tree.
                system.depth_cell[0] = None
                system.span_fuel_factor_cell[0] = (
                    1 + self._schema_unary_chain[declaration.name]
                )
                first_word = system.entries[0].word
                category_count = next(
                    (
                        index
                        for index, entry in enumerate(system.entries)
                        if entry.word != first_word
                    ),
                    len(system.entries),
                )
                system.schema_categories_cell[0] = tuple(
                    entry.category for entry in system.entries[:category_count]
                )
                system.schema_words_cell[0] = tuple(
                    dict.fromkeys(entry.word for entry in system.entries)
                )
            if not defer_guards:
                self._declare_item_family(system)
            attach_normal_forms(self, system)
            if (linear := linear_calls.get(declaration.name)) is not None:
                self._linear_goal_queries[declaration.name] = self._declare_linear_goal(
                    system, linear
                )
            query = outcome_calls.get(declaration.name)
            if query is not None:
                self._outcome_queries[declaration.name] = declare_outcomes(
                    self, system, query
                )
            boolean = boolean_calls.get(declaration.name)
            if boolean is not None:
                self._boolean_outcome_queries[declaration.name] = declare_outcomes(
                    self, system, boolean, boolean=True
                )
            proof = proof_calls.get(declaration.name)
            span_folds: list[QiecInterpretationDecl] = []
            for interpretation in interpretations.get(declaration.name, ()):
                if self._folds_certificates(system, interpretation):
                    self._certificate_interpretations.setdefault(
                        declaration.name, interpretation
                    )
                    self._certificate_folds.add(interpretation.name)
                else:
                    span_folds.append(interpretation)
            proof_declaration = span_folds[0] if span_folds else proof
            if proof_declaration is None and (
                system.name("Term") in map_sort_names or has_span_proofs(system)
            ):
                # A lexical span deduction's proofs are a family of the
                # module whether or not anything lists them.
                proof_declaration = declaration
            if proof_declaration is not None:
                self._lexical_proofs[declaration.name] = declare_lexical_proofs(
                    self, system, proof_declaration
                )
            if proof is not None:
                self._proof_queries[declaration.name] = declare_outcomes(
                    self, system, proof, proofs=True
                )
            if system.schematic:
                refusal = schematic_refusal(
                    SchematicSorts(
                        presented.presentation,
                        DeductionTerms(
                            system.item,
                            system.term_labels,
                            system.data_label_types,
                            self.registry.constructors,
                            self.registry.families,
                        ),
                    )
                )
                if refusal is not None:
                    self._fail(system.decl, refusal, code="qiec-program")
            if system.chart_refusal() is not None:
                self._refuse_charts(
                    system,
                    tuple(
                        call
                        for call in (
                            linear_calls.get(declaration.name),
                            outcome_calls.get(declaration.name),
                            boolean_calls.get(declaration.name),
                            proof_calls.get(declaration.name),
                        )
                        if call is not None
                    ),
                )
            elif not system.searched:
                declare_chart(self, system)
                declare_quotient(self, system)
            self._witness_queries[declaration.name] = witness_queries(
                self,
                system,
                tuple(
                    (
                        entry.word,
                        (ground_pattern(entry.category),)
                        if entry.form is None
                        else (
                            ground_pattern(entry.category),
                            ground_pattern(entry.form),
                        ),
                    )
                    for entry in system.entries
                ),
            )
            if system.chained:
                self._declare_chain_family(system)
            self._declare_deduction_instances(system)
            self._deductions[declaration.name] = system
        maps = declare_index_maps(self)
        # An interpretation over a deduction parameter folds certificates,
        # which are never reindexed; its check refuses its options.
        bounds = frozenset(bound.name for bound in self.source.syntax.bounds)
        for statement in self.source.syntax.statements:
            if (
                not isinstance(statement, QiecInterpretationDecl)
                or statement.deduction in bounds
                or not declares_reindexing(statement)
            ):
                continue
            system = self._deductions.get(statement.deduction)
            if system is None:
                self._fail(
                    statement,
                    "reindexing requires a lexical deduction",
                    code="qiec-reindexed-proof",
                )
            self._reindexed_sources[statement.name] = declare_reindexed_source(
                self,
                system,
                statement,
                maps,
            )
        reindexed_deductions = {
            statement.name: statement.deduction
            for statement in self.source.syntax.statements
            if isinstance(statement, QiecInterpretationDecl)
        }
        for call in calls:
            selector = proof_selector(call)
            if selector is None:
                continue
            target = call.args[0]
            assert isinstance(target, LetExprVar)
            source = self._reindexed_sources.get(selector.name)
            if source is None:
                self._fail(
                    selector,
                    f"{call.func} requires a reindexed proof interpretation of {target.name!r}",
                    code="qiec-reindexed-proof",
                )
            if target.name != reindexed_deductions[selector.name]:
                self._fail(
                    selector,
                    "proof interpretation belongs to a different deduction",
                    code="qiec-reindexed-proof",
                )
            name = target.name, selector.name
            if name not in self._reindexed_queries:
                self._reindexed_queries[name] = declare_outcomes(
                    self,
                    self._deductions[target.name],
                    call,
                    proofs=True,
                    reindexed=(selector.name, source),
                )
        self._outcome_keys = declare_outcome_key_types(
            self, tuple(call for call in calls if call.func in OUTCOME_CALLS)
        )

    def _declare_linear_goal(
        self: _Elaborator, system: _System, node: LetExprCall
    ) -> LinearGoalQuery:
        """Check a source query's binding-independent lexical weights."""
        if any(
            isinstance(rule.presented.rule.weight, ComputedRuleWeight)
            for rule in system.rules
        ):
            self._fail(
                node,
                "parse_linear cannot execute computed rule weights",
                code=LINEAR_CODE,
            )
        if (
            system.semiring.algebra != LOG_PROB.subject
            or not system.entries
            or system.uses_forms_cell[0]
            or system.depth_cell[0] is not None
            or system.normalized_cell[0]
        ):
            self._fail(
                node,
                "parse_linear requires an unnormalized lexical LogProb deduction "
                "without logical forms or a category depth bound",
                code=LINEAR_CODE,
            )
        lexicon: list[tuple[str, str]] = []
        for entry in system.entries:
            if not isinstance(entry.category, _Atom):
                self._fail(
                    node,
                    "parse_linear requires atomic lexical categories",
                    code=LINEAR_CODE,
                )
            lexicon.append((entry.word, entry.category.name))
        parameters = {}
        for index, rule in enumerate(system.rules):
            presented = rule.presented.rule
            if presented.weight is None:
                continue
            assert isinstance(presented.weight, ParameterId)
            if rule.parent is not None or any(
                not isinstance(binder, IndexBinder) or binder.sort != NAT
                for binder in presented.telescope
            ):
                self._fail(
                    node,
                    "parse_linear requires one binding-independent weight per rule "
                    "and does not accept inherited weights",
                    code=LINEAR_CODE,
                )
            parameters.setdefault(presented.weight, index)
        presented = system.presentation_cell[0]
        assert presented is not None
        try:
            semantics = DeductionLinearGoal(
                presentation=presented.presentation,
                lexicon=tuple(lexicon),
                parameters=tuple(parameters),
                start=system.start,
            )
        except (ValueError, dx.ValidationError) as error:
            self._fail_kernel(node, error, fallback=LINEAR_CODE)
        return register_linear_goal(self, system, semantics, tuple(parameters.values()))

    def _schema_parser_declarations(
        self: _Elaborator,
    ) -> list[tuple[DeductionDecl, DefineDecl]]:
        """Translate schema-backed parser definitions into deductions.

        Returns
        -------
        list[tuple[DeductionDecl, DefineDecl]]
            One synthetic deduction and its source definition for every
            ``define name = parser(...)`` over declared schemas.
        """
        statements = self.source.syntax.statements
        schemas = {
            statement.name: statement
            for statement in statements
            if isinstance(statement, SchemaDecl)
        }
        bundles = {
            statement.name: statement
            for statement in statements
            if isinstance(statement, BundleDecl)
        }
        objects = [
            statement for statement in statements if isinstance(statement, ObjectDecl)
        ]
        translated: list[tuple[DeductionDecl, DefineDecl]] = []
        for statement in statements:
            if not (
                isinstance(statement, DefineDecl)
                and isinstance(statement.expr, ExprParser)
            ):
                continue
            declaration = self._schema_parser_declaration(
                statement, statement.expr, schemas, bundles, objects
            )
            if declaration is not None:
                translated.append((declaration, statement))
        return translated

    def _schema_parser_declaration(
        self: _Elaborator,
        definition: DefineDecl,
        parser: ExprParser,
        schemas: dict[str, SchemaDecl],
        bundles: dict[str, BundleDecl],
        objects: list[ObjectDecl],
    ) -> DeductionDecl | None:
        """Build the deduction denoted by one schema parser definition.

        Returns
        -------
        DeductionDecl | None
            The deduction, or ``None`` for a parser whose unary rules
            cycle when the module is lowered without its programs.

        Raises
        ------
        QiecDiagnosticError
            If the parser's rules do not elaborate, with code
            ``qiec-program-gap`` for unary rules that cycle.
        """

        def expand(name: str, seen: frozenset[str]) -> list[str]:
            bundle = bundles.get(name)
            if bundle is None:
                return [name]
            if name in seen:
                self._fail(
                    definition,
                    f"bundle cycle through {name!r}",
                    code="qiec-program",
                )
            expanded: list[str] = []
            for member in bundle.rules:
                expanded.extend(expand(member, seen | {name}))
            return expanded

        rule_names: list[str] = []
        for name in parser.rules:
            rule_names.extend(expand(name, frozenset()))
        selected: list[tuple[str, SchemaDecl | None, RuleSchema | None]] = []
        for name in rule_names:
            schema = schemas.get(name)
            builtin = SCHEMA_REGISTRY.get(name)
            if schema is None and builtin is None:
                self._fail(
                    definition,
                    f"schema parser {definition.name!r} uses {name!r}, which is "
                    "neither a declared schema nor a built-in schema primitive; "
                    "morphism-backed parser rules require chart_fold and do not "
                    "have a finite schema projection",
                    code="qiec-program-gap",
                )
            selected.append((name, schema, builtin))
        if not selected:
            self._fail(
                definition,
                f"schema parser {definition.name!r} has no rules",
                code="qiec-program",
            )
        atoms = self._schema_parser_atoms(definition, parser, objects)
        categories = (
            CategorySystem.from_generators(
                list(atoms), list(parser.constructors), parser.depth
            )
            if parser.constructors is not None
            else CategorySystem.from_atoms_and_slash_depth(list(atoms), parser.depth)
        )
        occupied = set(atoms)

        def fresh(stem: str) -> str:
            candidate = stem
            suffix = 0
            while candidate in occupied:
                suffix += 1
                candidate = f"{stem}_{suffix}"
            occupied.add(candidate)
            return candidate

        # The position variables live in Nat. A generated unit lives in
        # Term, alongside atoms, and has its own nullary constructor.
        start_var, split_var, end_var = (fresh(name) for name in ("I", "K", "J"))
        unit = None
        if any(isinstance(category, UnitCategory) for category in categories):
            unit = fresh("QvrSchemaUnit")
            atoms = (*atoms, unit)
        category_patterns = tuple(
            self._category_object(category, unit) for category in categories
        )
        words = self._schema_parser_terminals(definition, parser, objects)
        learnable = (OptionEntry(key="learnable", value=OptionFlag()),)
        prefix_options = tuple(
            option
            for item in self.source.syntax.statements
            if isinstance(item, QiecInterpretationDecl)
            and item.deduction == definition.name
            for option in item.options
            if _schema_prefix_option(option)
        )
        if len(prefix_options) > 1:
            self._fail(
                definition,
                "a parser admits one grounded pre_fold interpretation",
                code="qiec-interpretation",
            )
        schema_runtime = None
        instances = []
        rule_system = None
        for name, schema, builtin in selected:
            if builtin is not None:
                piece = builtin
            else:
                assert schema is not None
                variables = frozenset(
                    name for parameter in schema.parameters for name in parameter.names
                )
                if (
                    isinstance(schema.domain, ObjectProduct)
                    and len(schema.domain.components) == 2
                ):
                    left, right = schema.domain.components
                    piece = PatternBinarySchema(
                        left, right, schema.codomain, variables, schema.name
                    )
                else:
                    piece = PatternUnarySchema(
                        schema.domain, schema.codomain, variables, schema.name
                    )
            if prefix_options:
                if (
                    isinstance(piece, PatternUnarySchema)
                    and piece._modal_endpoints is not None
                ):
                    modality, premise, conclusion = piece._modal_endpoints
                    if modality in categories._modal_patterns and (
                        premise is None or conclusion is None
                    ):
                        self._fail(
                            schema,
                            "a registered modal map under pre_fold needs closed plain payloads",
                            code="qiec-interpretation",
                        )
                ground = piece(categories)
                instances.append((name, ground))
                rule_system = ground if rule_system is None else rule_system + ground
            else:
                schema_runtime = (
                    piece if schema_runtime is None else schema_runtime | piece
                )
        if prefix_options:
            assert rule_system is not None
            try:
                self._schema_prefixes[definition.name] = _ground_schema_prefix(
                    prefix_options[0], categories, tuple(instances), rule_system
                )
            except ValueError as error:
                self._fail(prefix_options[0], str(error), code="qiec-interpretation")
        else:
            assert schema_runtime is not None
            rule_system = schema_runtime(categories)
        rules: list[SequentRule] = []
        for index, (result, left, right) in enumerate(rule_system.binary_rules):
            rules.append(
                SequentRule(
                    name=f"binary_{index}",
                    premises=(
                        self._span(start_var, split_var, category_patterns[left]),
                        self._span(split_var, end_var, category_patterns[right]),
                    ),
                    conclusion=self._span(
                        start_var, end_var, category_patterns[result]
                    ),
                    options=learnable,
                    line=definition.line,
                    col=definition.col,
                )
            )
        for index, (result, premise) in enumerate(rule_system.unary_rules):
            rules.append(
                SequentRule(
                    name=f"unary_{index}",
                    premises=(
                        self._span(start_var, end_var, category_patterns[premise]),
                    ),
                    conclusion=self._span(
                        start_var, end_var, category_patterns[result]
                    ),
                    options=learnable,
                    line=definition.line,
                    col=definition.col,
                )
            )
        chain = _longest_unary_chain(rule_system.unary_rules, len(category_patterns))
        if chain is None:
            if prefix_options:
                self._fail(
                    definition,
                    f"schema parser {definition.name!r} has unary rules that cycle; "
                    "a checked pre_fold needs a finite ground proof graph",
                    code="qiec-interpretation",
                )
            if not self.source.elaborate_programs:
                # Lowered again after the gap below: the module keeps its
                # other declarations and records the gap.
                return None
            self._fail(
                definition,
                f"schema parser {definition.name!r} has unary rules that "
                "cycle; its derivation trees are unbounded, and the reference "
                "machine, which enumerates them, has no elaboration of the "
                "closed-form sum the chart parser computes",
                code="qiec-program-gap",
            )
        self._schema_unary_chain[definition.name] = chain
        lexicon = tuple(
            LexiconEntry(
                words=(word,),
                category=LexiconCategoryFixed(category=category),
                lf=LetExprLiteral(value=0.0),
                options=learnable,
                line=definition.line,
                col=definition.col,
            )
            for word in words
            for category in category_patterns
        )
        start = parser.start if isinstance(parser.start, str) else "S"
        options = (
            OptionEntry(key="start", value=OptionName(value=start)),
            # `_read_deduction` requires a bound for unary rules. It is
            # replaced by dynamic span fuel after validation.
            OptionEntry(key="depth", value=OptionNumber(value=1.0)),
        )
        terminal = TypeName(name=parser.terminal or "Token")
        return DeductionDecl(
            name=definition.name,
            domain=terminal,
            codomain=terminal,
            options=options,
            atoms=atoms,
            rules=tuple(rules),
            lexicon=lexicon,
            docs=definition.docs,
            line=definition.line,
            col=definition.col,
        )

    def _schema_parser_atoms(
        self: _Elaborator,
        definition: DefineDecl,
        parser: ExprParser,
        objects: list[ObjectDecl],
    ) -> tuple[str, ...]:
        """Return the atom names of a schema parser's category algebra."""
        if parser.categories:
            return parser.categories
        residuated = [
            declaration
            for declaration in objects
            if isinstance(declaration.init, TypeFreeResiduated)
        ]
        if len(residuated) != 1:
            self._fail(
                definition,
                f"schema parser {definition.name!r} needs one FreeResiduated "
                "object or an explicit categories list",
                code="qiec-program",
            )
        generator = residuated[0].init.generators
        for declaration in objects:
            if generator in declaration.names and isinstance(
                declaration.init, TypeEnumSet
            ):
                return declaration.init.elements
        self._fail(
            definition,
            f"schema parser {definition.name!r} names the undeclared atom "
            f"inventory {generator!r}",
            code="qiec-program",
        )

    def _schema_parser_terminals(
        self: _Elaborator,
        definition: DefineDecl,
        parser: ExprParser,
        objects: list[ObjectDecl],
    ) -> tuple[str, ...]:
        """Return the terminal vocabulary of a schema parser."""
        if parser.terminal is None:
            self._fail(
                definition,
                f"schema parser {definition.name!r} requires terminal=<object>",
                code="qiec-program",
            )
        for declaration in objects:
            if parser.terminal in declaration.names and isinstance(
                declaration.init, TypeEnumSet
            ):
                return declaration.init.elements
        self._fail(
            definition,
            f"schema parser {definition.name!r} terminal {parser.terminal!r} "
            "must be a declared enum object",
            code="qiec-program-gap",
        )

    @staticmethod
    def _span(start: str, stop: str, category: ObjectExpr) -> ObjectEffectApply:
        """Return a chart item pattern over one span and category."""
        return ObjectEffectApply(
            effect=SPAN,
            args=(TypeName(name=start), TypeName(name=stop), category),
        )

    def _category_object(
        self: _Elaborator, category: Category, unit: str | None
    ) -> ObjectExpr:
        """Encode a finite category with the deduction's allocated unit symbol."""
        if isinstance(category, AtomicCategory):
            return TypeName(name=category.name)
        if isinstance(category, SlashCategory):
            return ObjectSlash(
                result=self._category_object(category.result, unit),
                argument=self._category_object(category.argument, unit),
                direction=category.direction,
            )
        if isinstance(category, ProductCategory):
            return ObjectProduct(
                components=(
                    self._category_object(category.left, unit),
                    self._category_object(category.right, unit),
                )
            )
        if isinstance(category, UnitCategory):
            assert unit is not None
            return TypeName(name=unit)
        if isinstance(category, ModalCategory):
            return ObjectEffectApply(
                effect=category.modality,
                args=(self._category_object(category.inner, unit),),
            )
        self._fail(
            self.source.syntax.statements[0],
            f"category term {category!r} has no QIEC chart encoding",
            code="qiec-program-gap",
        )

    def _declare_deduction_effects(self: _Elaborator) -> None:
        """Declare the ``Search`` and ``Settle`` effects and register them.

        The one operation of ``Search``, ``choose[a : Type, n : Nat] :
        a[Fin n] -> a``, is answered by resuming once per entry of
        the tensor. The one operation of ``Settle``, ``stop[a : Type] :
        (a, Bool, Real) -> a``, carries the value an iteration stopped
        at, whether the stop certifies it, and the residual of its last
        two iterates.

        Raises
        ------
        QiecDiagnosticError
            If the module declares an effect of either name itself.
        """
        for reserved in (SEARCH_EFFECT, SETTLE_EFFECT):
            if reserved in self.effects:
                self._fail(
                    self.source.syntax.statements[0],
                    f"effect {reserved!r} is reserved for deductions",
                    code="qiec-program",
                )
        settle_id = EffectId.derive(PRELUDE, "effect", SETTLE_EFFECT)
        value = TypeVariable(name="a")
        settle = EffectDef(
            ref=EffectRef(id=settle_id, name=SETTLE_EFFECT),
            telescope=(),
            operations=(
                OperationDef(
                    id=OperationId.derive(settle_id, "operation", SETTLE_STOP),
                    name=SETTLE_STOP,
                    telescope=(TypeBinder(name="a"),),
                    arguments=(
                        ArgumentDef(name="value", type=value),
                        ArgumentDef(name="certified", type=BOOL),
                        ArgumentDef(name="residual", type=REAL),
                    ),
                    result_type=value,
                ),
            ),
        )
        self.effects[SETTLE_EFFECT] = settle
        self.registry.register_effect(settle)
        effect_id = EffectId.derive(PRELUDE, "effect", SEARCH_EFFECT)
        ref = EffectRef(id=effect_id, name=SEARCH_EFFECT)
        element = TypeVariable(name="a")
        extent = IndexVariable(name="n", sort=NAT)
        operation = OperationDef(
            id=OperationId.derive(effect_id, "operation", SEARCH_CHOOSE),
            name=SEARCH_CHOOSE,
            telescope=(TypeBinder(name="a"), IndexBinder(name="n", sort=NAT)),
            arguments=(
                ArgumentDef(name="alternatives", type=tensor_type(element, (extent,))),
            ),
            result_type=element,
        )
        effect = EffectDef(ref=ref, telescope=(), operations=(operation,))
        self.effects[SEARCH_EFFECT] = effect
        self.registry.register_effect(effect)

    def _read_deduction(
        self: _Elaborator, declaration: DeductionDecl, *, defer_guards: bool = False
    ) -> _System:
        """Read a declaration's options, rules, and lexicon into patterns.

        Parameters
        ----------
        declaration : DeductionDecl
            The declaration.
        defer_guards
            Finish the matched patterns before checking and attaching
            guards that use the generated item declarations.

        Returns
        -------
        _System
            The system, with its symbols' slot sorts inferred.

        Raises
        ------
        QiecDiagnosticError
            If the semiring is unknown, an option has no elaboration, a
            rule fills a position slot with an atom or a structured
            term, or a rule's conclusion mentions a variable no premise
            binds.
        """
        try:
            choice = deduction_semiring(
                declaration, declared_instances(self.source.syntax.statements)
            )
        except SemiringError as error:
            self._fail(error, error.message, code="qiec-semiring")
        assert choice.kernel is not None
        declared = choice.kernel
        try:
            declared.require(DEDUCTION_LAWS, f"deduction {declaration.name!r}")
        except MissingLaw as missing:
            self._fail(declaration, str(missing), code="qiec-program")
        # An ``axioms`` morphism produces the axioms the agenda engine
        # starts from; on the reference machine the caller supplies them,
        # as for any system without a lexicon. An ``encoder`` over the
        # items attaches item embeddings for structural losses and leaves
        # the weights alone, so it does not concern the elaboration.
        depth_entry = find_option(declaration.options, "depth")
        depth: int | None = None
        if depth_entry is not None:
            if not isinstance(depth_entry.value, OptionNumber):
                self._fail(
                    declaration,
                    f"deduction {declaration.name!r} option depth must be a number",
                    code="qiec-program",
                )
            depth = int(depth_entry.value.value)
        start = get_option_name(
            declaration.options, "start", line=declaration.line, col=declaration.col
        )
        system = _System(
            decl=declaration, semiring=declared, start=start, depth_cell=[depth]
        )
        atoms = set(declaration.atoms)
        for symbol in (
            *declaration.atoms,
            *declaration.binders,
            *(constructor.name for constructor in declaration.item_constructors),
        ):
            self._check_vocabulary(system, symbol)
        for atom in declaration.atoms:
            system.symbols.setdefault(atom, [])
        self._read_data_types(declaration, system)
        data_slots = {
            (slot.symbol, slot.slot): slot.key for slot in declaration.data_slots
        }
        layouts: dict[str, list[Sort]] = {}
        for constructor in declaration.item_constructors:
            layout: list[Sort] = [
                "int"
                if isinstance(slot, NatSlot)
                else _data_sort(data_slots[constructor.name, index])
                if isinstance(slot, DataSlot)
                else "item"
                for index, slot in enumerate(constructor.slots)
            ]
            layouts[constructor.name] = layout
            system.symbols[constructor.name] = list(layout)
            if not layout:
                system.bare.add(constructor.name)
        for misplaced in misplaced_positions(declaration, position_slots(declaration)):
            rule_node = next(
                rule for rule in declaration.rules if rule.name == misplaced.rule
            )
            self._fail(
                rule_node, misplaced.message(declaration.name), code="qiec-program"
            )
        try:
            presented = deduction_presentation(
                declaration,
                self._deduction_guard_bodies,
                abstract=self._abstract_guard_callees,
                callees={body.id: body for body in self._guard_callee_bodies.values()},
                defer_guards=defer_guards,
            )
        except DeductionPresentationError as refusal:
            self._fail(refusal, str(refusal), code="qiec-program")
        system.presentation_cell[0] = presented
        system.uses_forms_cell[0] = presented.uses_forms
        if presented.presentation.laws:
            # The view's operation images are item terms, so their heads
            # are constructors of the item family at the arity the view
            # gives them, whether or not a rule writes them.
            for operation in presented.presentation.laws.operations:
                self._term_pattern(operation.template, system)
        for item in presented.rules:
            rule = item.source
            premises = tuple(
                self._judgment_pattern(premise.judgment, system)
                for premise in item.rule.premises
            )
            conclusion = self._judgment_pattern(item.rule.conclusion, system)
            views = tuple(
                self._term_pattern(view.pattern, system) for view in item.rule.views
            )
            bound = {
                name
                for pattern in (*premises, *views)
                for name in _pattern_variables(pattern)
            }
            unbound = [
                name for name in _pattern_variables(conclusion) if name not in bound
            ]
            reason = (
                None
                if not unbound
                else "a schematic rule stands for infinitely many ground "
                "instances, so only the Boolean semiring gives it a meaning, "
                f"and the deduction is weighted in {system.semiring.algebra!r}"
                if system.semiring.algebra != BOOLEAN.subject
                else "the depth bound is checked when an item is concluded, and "
                "instantiating a schematic variable later deepens it"
                if depth is not None
                else None
            )
            if reason is not None:
                self._fail(
                    rule,
                    f"rule {rule.name!r} concludes with {', '.join(unbound)!r}, "
                    f"which no premise binds; {reason}",
                    code="qiec-program",
                )
            if isinstance(item.rule.weight, ComputedRuleWeight) and (
                system.semiring.algebra != LOG_PROB.subject
            ):
                self._fail(
                    rule,
                    f"rule {rule.name!r} computed weight requires LogProb",
                    code="qiec-deduction-rule-weight",
                )
            system.rules.append(
                _Rule(
                    presented=item,
                    premises=premises,
                    views=views,
                    conclusion=conclusion,
                )
            )
        self._read_lexicon(declaration, atoms, system)
        mode, mode_refusal = normalization_mode(declaration)
        if mode_refusal is not None:
            self._fail(mode_refusal, mode_refusal.message, code="qiec-program")
        if mode == "lhs":
            file_rows = (
                tuple(
                    (word, category)
                    for word, category, _form in load_lexicon_tsv(
                        declaration.lexicon_from_file, declaration
                    )
                )
                if declaration.lexicon_from_file is not None
                else ()
            )
            analysis = production_groups(
                declaration,
                position_slots(declaration),
                file_rows,
                semiring=declared,
            )
            if analysis.refusals:
                first = analysis.refusals[0]
                self._fail(
                    first,
                    f"{first.message} (required by normalize=lhs)",
                    code="qiec-program",
                )
            system.normalized_cell[0] = True
            system.groups_cell[0] = analysis.groups
            system.table.update(
                {
                    production.key: position
                    for position, production in enumerate(
                        production
                        for group in analysis.groups
                        if len(group.productions) > 1
                        for production in group.productions
                    )
                }
            )
        self._infer_sorts(system)
        for constructor in declaration.item_constructors:
            if system.symbols[constructor.name] != layouts[constructor.name]:
                self._fail(
                    constructor,
                    f"constructor {constructor.name!r} has a declared Item slot "
                    "used as a position",
                    code="qiec-program",
                )
        system.span_shaped_cell[0] = bool(system.entries) and all(
            _is_span(pattern)
            for rule in system.rules
            for pattern in (*rule.premises, rule.conclusion)
        )
        tolerance = get_option_float(
            declaration.options, "tolerance", line=declaration.line, col=declaration.col
        )
        system.tolerance_cell[0] = float(tolerance) if tolerance is not None else 0.0
        system.closure[:] = [
            index for index, rule in enumerate(system.rules) if len(rule.premises) == 1
        ]
        system.cyclic_cell[0] = _may_cycle(system)
        if system.entries and not system.schema_categories_cell[0]:
            # A search derives an item from the items it needs, so it
            # applies when that recursion is bounded: by spans that shrink,
            # or by yields that a linear rule splits. Otherwise the chart
            # computes every item from the axioms upward, which needs no
            # such bound.
            system.unsearchable_cell[0] = (
                _unbounded_span_search(system)
                if system.span_shaped_cell[0]
                else self._read_heads(system)
            )
        if system.entries and presented.presentation.laws:
            # A search derives an item from the items it needs by their
            # written shape; under structural laws an item stands for its
            # class, which the chart matches.
            system.unsearchable_cell[0] = (
                "its items are taken modulo structural laws, which the chart matches"
            )
        elif system.entries and reads_normal_forms(declaration):
            # A search derives an item from the items it needs, and the
            # items whose rules build a term with a given normal form are
            # not read off the rules; the chart normalizes what each builds.
            system.unsearchable_cell[0] = (
                "its item slots read terms by normal form, which the chart computes"
            )
        elif (
            system.entries
            and system.unsearchable_cell[0] is None
            and (listed := demanded_listings(self, system))
        ):
            # A search derives an item from the items it needs, so it meets
            # only what the start item rests on, and a listing holds every
            # item. One route runs the whole deduction, so its entry reads
            # the same chart the listing does.
            if (growing := _growing_rule(system)) is not None:
                self._fail(
                    growing.source,
                    f"deduction {declaration.name!r} cannot provide "
                    f"{' and '.join(repr(name) for name in listed)}: a chart "
                    "would hold every derived item, and there are infinitely "
                    f"many, since what rule {growing.source.name!r} concludes is "
                    "a larger premise of the same rule; bound the items with "
                    "the deduction's `depth`",
                    code="qiec-program",
                )
            system.unsearchable_cell[0] = (
                f"the program names {' and '.join(listed)}, which list every "
                "derived item, and only the chart holds them all"
            )
        return system

    def _read_heads(self: _Elaborator, system: _System) -> str | None:
        """Number the heads of a yield-directed system, or say why no search applies.

        A rule with a positional conclusion must have at least one premise
        and be linear so its yield covers at least one token. A rule whose
        conclusion has no positions erases its premises' positions, as a
        test that some item exists anywhere in the sentence does; its
        premises' positions range over the whole sentence. Items without
        positions are derived only by erasing rules, so a positional rule
        with such a premise fires only if the deduction has an erasing
        rule, and then it is refused, since its premise could rest on its
        own conclusion.

        The search derives an item from its head and frame alone, and
        matches the derived item against a premise's pattern only after
        deriving it. A unary rule with positions derives its premise over
        the conclusion's yield, so the recursion is bounded exactly when
        the heads of these rules, each conclusion's head followed by its
        premise's, form no cycle; a cycle the rules' other arguments would
        break, such as ``span(I, J, np) |- cat(I, J)`` beside
        ``cat(I, J) |- span(I, J, S)``, still recurses, since the search
        does not see those arguments.

        Parameters
        ----------
        system : _System
            A system with a lexicon whose rules do not all relate spans.

        Returns
        -------
        str or None
            ``None`` when the search by heads and components bounds every
            derivation; otherwise why it does not: an item without a head,
            a positional rule without premises or one that is not linear
            in the multiple context-free sense,
            a positional rule with a premise without positions that an
            erasing rule could derive, rules among items without positions
            that may form a cycle, or unary rules with positions whose
            heads form a cycle. The chart computes such a system.
        """
        heads: list[str] = [SPAN]
        erasing = any(
            not _has_positions(system, rule.conclusion) for rule in system.rules
        )
        unpositioned: dict[str, set[str]] = {}
        preserving: dict[str, set[str]] = {}
        for index, rule in enumerate(system.rules):
            for pattern in (*rule.premises, rule.conclusion):
                if not isinstance(pattern, (_Atom, _App)):
                    return (
                        f"rule {rule.source.name!r} has a premise or conclusion "
                        "that is not an item with a head symbol; a lexical "
                        "deduction whose items are not all spans derives each "
                        "item by its head"
                    )
            free = [
                premise
                for premise in rule.premises
                if not _has_positions(system, premise)
            ]
            if _has_positions(system, rule.conclusion):
                if not rule.premises:
                    # Yield search requires every premise to cover a token.
                    # A ground item can have empty yield, so a rule using
                    # it need not shrink the remaining premises' yields.
                    return (
                        f"rule {rule.source.name!r} derives an item with positions "
                        "without premises, which the search by yields cannot "
                        "assume covers a token"
                    )
                if free and not erasing:
                    # Every item an erasing rule does not derive covers a
                    # token: an axiom covers one, and a linear rule's
                    # conclusion covers its premises'. Without erasing
                    # rules a premise without positions is never derived,
                    # and the rule never fires, in either evaluator.
                    continue
                if free:
                    return (
                        f"rule {rule.source.name!r} derives an item with "
                        "positions from an item without them, which an erasing "
                        "rule derives from items with positions; the search by "
                        "yields cannot bound that recursion"
                    )
                plan = _yield_plan(system, rule)
                if isinstance(plan, str):
                    return (
                        f"rule {rule.source.name!r}: {plan}; a lexical deduction "
                        "whose items are not all spans derives items by their "
                        "yields, which needs every rule to concatenate its "
                        "premises' position pairs into its conclusion's"
                    )
                if len(rule.premises) == 1:
                    # Every live premise covers a token, so only a unary
                    # rule derives its premise over the conclusion's yield.
                    preserving.setdefault(_head(rule.conclusion), set()).add(
                        _head(rule.premises[0])
                    )
            else:
                unpositioned.setdefault(_head(rule.conclusion), set()).update(
                    _head(premise) for premise in free
                )
            system.live.append(index)
            for pattern in (*rule.premises, rule.conclusion):
                if _head(pattern) not in heads:
                    heads.append(_head(pattern))
        if _heads_cycle(unpositioned):
            return (
                f"deduction {system.decl.name!r} has rules among items without "
                "positions that may form a cycle, which the search by yields "
                "cannot bound"
            )
        if _heads_cycle(preserving):
            return (
                f"deduction {system.decl.name!r} has unary rules whose heads form "
                "a cycle; a lexical deduction whose items are not all spans "
                "derives an item from its head and yield, which a cycle of "
                "unary rules does not shrink"
            )
        system.heads[:] = heads
        return None

    def _judgment_pattern(
        self: _Elaborator, judgment: Judgment, system: _System
    ) -> Pattern:
        """The pattern of a judgment of the deduction's presentation.

        Parameters
        ----------
        judgment : Judgment
            A premise or conclusion.
        system : _System
            The system, whose symbol table the heads join.

        Returns
        -------
        Pattern
            An atom for a judgment form written as an atom, else the
            head applied to the patterns of the arguments.
        """
        presented = system.presentation_cell[0]
        assert presented is not None
        head = presented.families[judgment.family].name
        if head == TERM_ITEM:
            (term,) = judgment.arguments
            return self._term_pattern(term, system)
        if presented.forms[head].kind == "atom":
            self._note_atom(system, head)
            return _Atom(name=head)
        args = tuple(self._term_pattern(term, system) for term in judgment.arguments)
        self._note_symbol(system, head, len(args))
        return _App(symbol=head, args=args)

    def _read_data_types(
        self: _Elaborator, declaration: DeductionDecl, system: _System
    ) -> None:
        """Resolve the data types a deduction's slots hold to kernel families.

        Composition described each data type and named its constructors
        by label; here each type is lowered and each label is bound to
        the family's checked constructor, with its field types at the
        type's arguments.

        Parameters
        ----------
        declaration : DeductionDecl
            The deduction, as composed.
        system : _System
            The system, whose data tables are filled in.

        Raises
        ------
        QiecDiagnosticError
            If a data type does not lower to a declared family's
            application.
        """
        for index, described in enumerate(declaration.data):
            type_ = self._lower_type(described.type, ())
            family = next(
                (
                    family
                    for family in self.families.values()
                    if isinstance(type_, TypeApplication)
                    and family.type_constructor == type_.constructor
                ),
                None,
            )
            if not isinstance(type_, TypeApplication) or family is None:
                self._fail(
                    declaration,
                    f"deduction {declaration.name!r} holds {described.key!r}, which "
                    "is not a declared family",
                    code="qiec-program",
                )
            declared = {
                constructor.name: constructor
                for constructor in self.constructors.values()
                if constructor.family == family.id
            }
            constructors = tuple(
                (described.label(constructor.name), declared[constructor.name])
                for constructor in described.constructors
            )
            system.data[described.key] = _DataType(
                key=described.key,
                index=index,
                type=type_,
                constructors=constructors,
                fields=tuple(
                    (label, constructor_field_types(family, constructor, type_))
                    for label, constructor in constructors
                ),
            )
            for label, _ in constructors:
                system.data_labels[label] = described.key

    def _term_pattern(self: _Elaborator, term: IndexTerm, system: _System) -> Pattern:
        """The pattern of an argument of the deduction's presentation.

        Parameters
        ----------
        term : IndexTerm
            The argument.
        system : _System
            The system, whose symbol table the applied heads join.

        Returns
        -------
        Pattern
            A variable, a literal, a string, an atom, an instantiation of
            a syntax term, or an application.
        """
        presented = system.presentation_cell[0]
        assert presented is not None
        if isinstance(term, IndexVariable):
            return _Wild(name=term.name)
        if isinstance(term, IndexLiteral):
            if isinstance(term.value, int):
                return _Lit(value=term.value)
            if term.sort == TEXT:
                return _Text(value=term.value)
            if presented.forms[term.value].kind == "numeral":
                return _Lit(value=int(term.value))
            if term.value not in system.data_labels:
                self._note_atom(system, term.value)
            return _Atom(name=term.value)
        if isinstance(term, IndexSum):
            # The presentation reads a sum only from `N + k`.
            assert len(term.terms) == 1 and isinstance(term.terms[0], IndexVariable)
            return _Offset(variable=term.terms[0].name, offset=term.constant)
        if isinstance(term, IndexInstantiation):
            # The presentation reads an instantiation from a pattern
            # variable, which only substitution replaces.
            assert isinstance(term.body, IndexVariable)
            return _Inst(
                variable=term.body.name,
                values=tuple(self._term_pattern(item, system) for item in term.values),
                parameters=term.parameters,
                depth=term.depth,
                key=(
                    f"{render_static(term.body)}"
                    f"[{', '.join(render_static(value) for value in term.values)}]"
                    f"^{term.depth}"
                ),
            )
        assert isinstance(term, IndexConstructor)
        args = tuple(self._term_pattern(item, system) for item in term.arguments)
        if term.name not in system.data_labels:
            self._note_symbol(system, term.name, len(args))
        return _App(symbol=term.name, args=args)

    def _note_atom(self: _Elaborator, system: _System, atom: str) -> None:
        """Record an atom used as an item on its own.

        Parameters
        ----------
        system : _System
            The system.
        atom : str
            The atom.

        Raises
        ------
        QiecDiagnosticError
            If the atom is also applied to arguments.
        """
        if system.symbols.get(atom):
            self._fail(
                system.decl,
                f"deduction {system.decl.name!r} uses {atom!r} both bare and applied",
                code="qiec-program",
            )
        self._check_vocabulary(system, atom)
        system.bare.add(atom)

    def _check_vocabulary(self: _Elaborator, system: _System, symbol: str) -> None:
        """Refuse a vocabulary symbol that takes a reserved member's name.

        Composition refuses a symbol a signature declares; this reads the
        symbols of the elaborated deduction, declared or applied by its
        rules and entries.

        Parameters
        ----------
        system : _System
            The system.
        symbol : str
            The symbol.

        Raises
        ------
        QiecDiagnosticError
            If `vocabulary_refusal` refuses its name.
        """
        declared = {
            *system.decl.atoms,
            *system.decl.binders,
            *(constructor.name for constructor in system.decl.item_constructors),
        }
        verb = "declares" if symbol in declared else "applies"
        reason = vocabulary_refusal(f"deduction {system.decl.name!r} {verb}", symbol)
        if reason is not None:
            self._fail(system.decl, reason, code="qiec-program")

    def _folds_certificates(
        self: _Elaborator, system: _System, interpretation: QiecInterpretationDecl
    ) -> bool:
        """Whether an interpretation folds a deduction's finite certificates.

        A deduction with no span proofs has only its certificates to fold. A
        lexical span deduction has its span proofs too, and an interpretation
        folds the family whose leaves its clauses name: ``axiom fact`` and
        ``axiom lexical`` are a certificate's leaves, every other axiom is a
        leaf of the span proofs.

        Parameters
        ----------
        system : _System
            The deduction.
        interpretation : QiecInterpretationDecl
            An interpretation over it.

        Returns
        -------
        bool
            ``True`` when the interpretation folds the certificates.

        Raises
        ------
        QiecDiagnosticError
            If it names leaves of both proof families of the deduction.
        """
        if not has_span_proofs(system):
            return True
        leaves = certificate_leaves(interpretation)
        if not leaves:
            return False
        others = [
            clause
            for clause in interpretation.clauses
            if clause.constructor_kind == "axiom" and clause not in leaves
        ]
        if others:
            self._fail(
                others[0],
                f"interpretation {interpretation.name!r} names axiom "
                f"{leaves[0].constructor!r}, a leaf of the certificates "
                f"{source_spelling(system.name(CERTIFICATE))}, and axiom "
                f"{others[0].constructor!r}, a leaf of the span proofs "
                f"{source_spelling(system.name('SpanProof'))}; an interpretation "
                "folds one proof family",
                code="qiec-interpretation",
            )
        return True

    def _note_symbol(
        self: _Elaborator, system: _System, symbol: str, arity: int
    ) -> None:
        """Record an applied symbol and its arity.

        A declared atom applied to arguments is a constructor of that
        arity, as the classic engine reads it, unless it is also used
        bare.

        Parameters
        ----------
        system : _System
            The system.
        symbol : str
            The symbol.
        arity : int
            How many arguments it takes.

        Raises
        ------
        QiecDiagnosticError
            If the symbol is applied at two arities, or is an atom also
            used bare.
        """
        existing = system.symbols.get(symbol)
        if existing is None or (not existing and symbol not in system.bare):
            self._check_vocabulary(system, symbol)
            system.symbols[symbol] = ["item"] * arity
        elif len(existing) != arity:
            self._fail(
                system.decl,
                f"deduction {system.decl.name!r} applies {symbol!r} to both "
                f"{len(existing)} and {arity} arguments",
                code="qiec-program",
            )

    def _read_lexicon(
        self: _Elaborator, declaration: DeductionDecl, atoms: set[str], system: _System
    ) -> None:
        """Expand the lexicon into entries with pattern-form categories and forms.

        Parameters
        ----------
        declaration : DeductionDecl
            The declaration.
        atoms : set[str]
            The declared atoms.
        system : _System
            The system the entries join.

        Raises
        ------
        QiecDiagnosticError
            If a restricted category names an undeclared atom, or a
            logical form uses an expression outside the constructor
            language.
        """
        raw: list[
            tuple[
                str,
                LexiconCategoryFixed | None,
                LetExprNode | None,
                bool,
                tuple[str, ...],
                tuple[str, ...],
                str,
            ]
        ] = []
        entry_names: set[str] = set()
        for entry in declaration.lexicon:
            learnable = get_option_flag(entry.options, "learnable")
            entry_name = ""
            entry_options = tuple(
                option for option in entry.options if option.key == "entry"
            )
            if entry_options:
                value = entry_options[0].value
                if len(entry_options) != 1 or not isinstance(value, OptionName):
                    self._fail(
                        entry,
                        "lexical entry requires one name in #[entry=NAME]",
                        code="qiec-reindexed-proof",
                    )
                entry_name = value.value
                if entry_name in entry_names:
                    self._fail(
                        entry,
                        f"duplicate lexical entry {entry_name!r}",
                        code="qiec-reindexed-proof",
                    )
                entry_names.add(entry_name)
            if entry.lf is None and (not entry_name or system.uses_forms_cell[0]):
                self._fail(
                    entry,
                    "a lexical entry without a logical form needs #[entry=NAME] "
                    "and a deduction whose spans have no logical-form slot",
                    code="qiec-reindexed-proof",
                )
            if isinstance(entry.category, LexiconCategoryFixed):
                candidates: tuple[str, ...] = ()
            elif isinstance(entry.category, LexiconCategoryWildcard):
                candidates = tuple(declaration.atoms)
            elif isinstance(entry.category, LexiconCategoryRestricted):
                unknown = [name for name in entry.category.atoms if name not in atoms]
                if unknown:
                    self._fail(
                        declaration,
                        f"deduction {declaration.name!r}: lexicon entry restricts its "
                        f"category to {', '.join(unknown)!r}, not declared atoms",
                        code="qiec-program",
                    )
                candidates = tuple(entry.category.atoms)
            else:
                self._fail(
                    declaration,
                    f"deduction {declaration.name!r}: lexicon entry has an unknown "
                    "category kind",
                    code="qiec-program",
                )
            fixed = (
                entry.category
                if isinstance(entry.category, LexiconCategoryFixed)
                else None
            )
            if entry_name and fixed is None:
                self._fail(
                    entry,
                    "named typed lexical entries require fixed categories",
                    code="qiec-reindexed-proof",
                )
            for word in entry.words:
                raw.append(
                    (
                        word,
                        fixed,
                        entry.lf,
                        learnable,
                        candidates,
                        entry.weights,
                        entry_name,
                    )
                )
        if declaration.lexicon_from_file is not None:
            learnable = get_option_flag(
                declaration.lexicon_from_file_options, "learnable"
            )
            for word, category, form in load_lexicon_tsv(
                declaration.lexicon_from_file, declaration
            ):
                raw.append(
                    (
                        word,
                        LexiconCategoryFixed(category=category),
                        form,
                        learnable,
                        (),
                        (),
                        "",
                    )
                )
        binders = frozenset(declaration.binders)
        for word, fixed, form_expr, learnable, candidates, families, entry_name in raw:
            form = (
                self._form_pattern(form_expr, atoms, binders, system, declaration)
                if system.uses_forms_cell[0] and form_expr is not None
                else None
            )
            if fixed is not None:
                presented = system.presentation_cell[0]
                assert presented is not None
                term = category_term(presented, fixed.category)
                category = self._term_pattern(term, system)
                system.entries.append(
                    _Entry(
                        word=word,
                        category=category,
                        form=form,
                        learnable=learnable,
                        families=families,
                        entry_name=entry_name,
                        category_ground=evaluate_index(term, {})
                        if entry_name
                        else None,
                    )
                )
            else:
                for atom in candidates:
                    system.entries.append(
                        _Entry(
                            word=word,
                            category=_Atom(name=atom),
                            form=form,
                            learnable=True,
                            families=families,
                        )
                    )
        if system.entries:
            sorts: list[Sort] = ["int", "int", "item", "item"]
            system.symbols[SPAN] = sorts[: 4 if system.uses_forms_cell[0] else 3]

    def _form_pattern(
        self: _Elaborator,
        expr: LetExprNode,
        atoms: set[str],
        binders: frozenset[str],
        system: _System,
        declaration: DeductionDecl,
    ) -> Pattern:
        """Convert a logical form into a ground pattern with numbered binders.

        Parameters
        ----------
        expr : LetExprNode
            The form.
        atoms : set[str]
            The declared atoms.
        binders : frozenset[str]
            The constructors whose first argument binds a variable.
        system : _System
            The system, whose symbol table the heads join.
        declaration : DeductionDecl
            The declaration, for diagnostics.

        Returns
        -------
        Pattern
            The pattern, with bound variables by de Bruijn index so
            alpha-equivalent forms are equal.

        Raises
        ------
        QiecDiagnosticError
            If the form uses an expression that is not a constructor
            application, an atom, a bound variable, or an integer.
        """
        presented = system.presentation_cell[0]
        assert presented is not None
        lexical_arities = presented.lexical_arities

        def visit(node: LetExprNode, scope: tuple[str, ...]) -> Pattern:
            """Convert one subterm.

            Parameters
            ----------
            node : LetExprNode
                The subterm.
            scope : tuple[str, ...]
                The names the binders around it bind, innermost last.

            Returns
            -------
            Pattern
                The pattern.
            """
            if isinstance(node, LetExprVar):
                if node.name in scope:
                    self._note_symbol(system, BOUND, 1)
                    return _Bound(index=scope[::-1].index(node.name))
                if node.name in atoms:
                    self._note_atom(system, node.name)
                    return _Atom(name=node.name)
                self._fail(
                    node,
                    f"deduction {declaration.name!r}: logical form names "
                    f"{node.name!r}, which is neither an atom nor bound",
                    code="qiec-program",
                )
            if isinstance(node, LetExprLiteral):
                if float(node.value).is_integer():
                    return _Lit(value=int(node.value))
                self._fail(
                    declaration,
                    f"deduction {declaration.name!r}: logical form holds the real "
                    f"{node.value!r}; items carry integers",
                    code="qiec-program",
                )
            if isinstance(node, LetExprCall):
                if node.arg_names:
                    self._fail(
                        node,
                        f"term constructor {node.func!r} requires positional fields",
                        code="qiec-program",
                    )
                if node.func in binders and node.args:
                    first = node.args[0]
                    if not isinstance(first, LetExprVar):
                        self._fail(
                            declaration,
                            f"deduction {declaration.name!r}: binder {node.func!r} "
                            "binds a name in its first argument",
                            code="qiec-program",
                        )
                    inner = (*scope, first.name)
                    self._note_symbol(system, BOUND, 1)
                    args = (
                        _Bound(index=0),
                        *(visit(item, inner) for item in node.args[1:]),
                    )
                else:
                    args = tuple(visit(item, scope) for item in node.args)
                arity = lexical_arities.get(node.func, len(args))
                if len(args) != arity:
                    self._fail(
                        declaration,
                        f"term constructor {node.func!r} has conflicting "
                        f"arities {arity} and {len(args)}",
                        code="qiec-program",
                    )
                self._note_symbol(system, node.func, arity)
                return _App(symbol=node.func, args=args)
            self._fail(
                declaration,
                f"deduction {declaration.name!r}: logical form uses a "
                f"{type(node).__name__}, which is not a constructor term",
                code="qiec-program",
            )

        return visit(expr, ())

    def _infer_sorts(self: _Elaborator, system: _System) -> None:
        """Fix each constructor slot's sort from how the system uses it.

        A slot holds a chart position where `position_slots` infers one, as
        it does for the agenda compiler too, and data where the data
        inference gives it a type. Every other slot holds an item.

        Parameters
        ----------
        system : _System
            The system, whose symbol table is updated in place.
        """
        # A deduction with binders has bound-variable items in its language
        # whether or not an entry uses one, so every deduction extending
        # the same signature has the same item constructors.
        if system.decl.binders or BOUND in system.symbols:
            system.symbols[BOUND] = ["int"]
        for symbol, flags in position_slots(system.decl).items():
            sorts = system.symbols.get(symbol)
            if sorts is None:
                continue
            for index, positional in enumerate(flags[: len(sorts)]):
                if positional:
                    sorts[index] = "int"
        for slot in system.decl.data_slots:
            system.symbols[slot.symbol][slot.slot] = _data_sort(slot.key)

    def deduction_item_families(self: _Elaborator) -> dict[str, str]:
        """Each declared deduction's name mapped to its item family's name.

        Returns
        -------
        dict[str, str]
            One entry per deduction whose item family is declared, in
            declaration order; empty before the deduction pass runs.
        """
        systems: Mapping[str, _System] = getattr(self, "_deductions", {})
        return {
            name: family.name
            for name, system in systems.items()
            if (family := system.family_cell[0]) is not None
        }

    def _declare_item_family(self: _Elaborator, system: _System) -> None:
        """Declare the deduction's item family and register it.

        Parameters
        ----------
        system : _System
            The system.

        Raises
        ------
        QiecDiagnosticError
            If the kernel rejects a declaration.
        """
        family_name = system.name("Item")
        family_id = FamilyId.owned(
            self.source.module_name, family_name, "family", family_name
        )
        names = tuple(system.symbols)
        constructor_ids = tuple(
            ConstructorId.declared(family_id, system.declared(symbol))
            for symbol in names
        )
        family = FamilyDecl(
            id=family_id,
            name=family_name,
            parameters=(),
            indices=(),
            constructors=constructor_ids,
        )
        system.family_cell[0] = family
        item = TypeApplication(constructor=family.type_constructor, arguments=())
        self.families[family_name] = family
        self.registry.register_family(family)
        for symbol, identity in zip(names, constructor_ids, strict=True):
            fields = tuple(
                FieldDef(
                    name=f"arg{position}",
                    type=INT
                    if sort in ("int", "integer")
                    else STRING
                    if sort == "text"
                    else system.data[sort.key].type
                    if isinstance(sort, _DataSort)
                    else item,
                )
                for position, sort in enumerate(system.symbols[symbol])
            )
            constructor = ConstructorDecl(
                id=identity,
                family=family_id,
                name=system.declared(symbol),
                telescope=(),
                fields=fields,
                result_indices=(),
            )
            system.constructors[symbol] = constructor
            self.constructors[constructor.name] = constructor
            self.registry.register_constructor(constructor)

    def _frame_width(self: _Elaborator, system: _System) -> int:
        """The most position slots any head of a yield-directed system has.

        Parameters
        ----------
        system : _System
            The system.

        Returns
        -------
        int
            The number of frame arguments its derivation takes.
        """
        return max(
            sum(1 for sort in system.symbols[head] if sort == "int")
            for head in system.heads
        )

    def _declare_chain_family(self: _Elaborator, system: _System) -> None:
        """Declare the family of item chains a cyclic closure carries.

        A chain is ``nil`` or ``cons(item, chain)``: the items a chain of
        unary rules has visited, most recent first, against which each
        new conclusion is counted.

        Parameters
        ----------
        system : _System
            The system, whose item family is declared.
        """
        family_name = system.name("Chain")
        family_id = FamilyId.owned(
            self.source.module_name, family_name, "family", family_name
        )
        symbols = ("nil", "cons")
        constructor_ids = tuple(
            ConstructorId.declared(family_id, system.name(f"chain_{symbol}"))
            for symbol in symbols
        )
        family = FamilyDecl(
            id=family_id,
            name=family_name,
            parameters=(),
            indices=(),
            constructors=constructor_ids,
        )
        system.chain_family_cell[0] = family
        chain = TypeApplication(constructor=family.type_constructor, arguments=())
        self.families[family_name] = family
        self.registry.register_family(family)
        fields_of = {
            "nil": (),
            "cons": (
                FieldDef(name="head", type=system.item),
                FieldDef(name="tail", type=chain),
            ),
        }
        for symbol, identity in zip(symbols, constructor_ids, strict=True):
            constructor = ConstructorDecl(
                id=identity,
                family=family_id,
                name=system.name(f"chain_{symbol}"),
                telescope=(),
                fields=fields_of[symbol],
                result_indices=(),
            )
            system.chain_constructors[symbol] = constructor
            self.constructors[constructor.name] = constructor
            self.registry.register_constructor(constructor)

    def _declare_deduction_instances(self: _Elaborator, system: _System) -> None:
        """Allocate the deduction's search, weight and settlement instances.

        Parameters
        ----------
        system : _System
            The system.
        """
        search = self.effects[SEARCH_EFFECT]
        choice_name = system.interface("choice")
        entry = instantiate_effect(
            search.ref,
            module=self.source.module_name,
            lexical_path=("instances", choice_name),
        )
        system.choice_cell[0] = NamedEffectInstance(
            name=choice_name,
            entry=entry,
            origin=self._origin(
                system.decl, ("instances", choice_name), "effect-instance"
            ),
        )
        self.instances[choice_name] = system.choice_cell[0]
        weight_effect = self._prelude_effect("Weight")
        weight_name = system.interface("weight")
        entry = instantiate_effect(
            weight_effect.apply((system.carrier,)),
            module=self.source.module_name,
            lexical_path=("instances", weight_name),
        )
        system.weight_cell[0] = NamedEffectInstance(
            name=weight_name,
            entry=entry,
            origin=self._origin(
                system.decl, ("instances", weight_name), "effect-instance"
            ),
        )
        self.instances[weight_name] = system.weight_cell[0]
        settle_name = system.interface("settlement")
        entry = instantiate_effect(
            self.effects[SETTLE_EFFECT].ref,
            module=self.source.module_name,
            lexical_path=("instances", settle_name),
        )
        system.settle_cell[0] = NamedEffectInstance(
            name=settle_name,
            entry=entry,
            origin=self._origin(
                system.decl, ("instances", settle_name), "effect-instance"
            ),
        )
        self.instances[settle_name] = system.settle_cell[0]

    # ------------------------------------------------------------------
    # computations

    def _declare_deductions(self: _Elaborator) -> tuple[NamedComputation, ...]:
        """Elaborate every deduction into its handlers and computations.

        Returns
        -------
        tuple[NamedComputation, ...]
            The deductions' computations in source order: for each, the
            equality, rendering, and goal computations, the axiom and
            derivation computations, and the entry.

        Raises
        ------
        QiecDiagnosticError
            If a body fails to check.
        """
        computations: list[NamedComputation] = []
        weighted = _weighted_deductions(self.source.syntax.statements)
        for name, system in getattr(self, "_deductions", {}).items():
            computations.extend(self._elaborate_deduction(system))
            if name in weighted and system.normalized_cell[0]:
                computations.extend(self._elaborate_deduction(system, weighted=True))
        return tuple(computations)

    def _check_computed_rule_weight_bodies(
        self: _Elaborator, computations: tuple[NamedComputation, ...]
    ) -> None:
        """Check reachable code for effects hidden by a locally handled row."""
        annotated = [
            (rule.source, weight)
            for system in self._deductions.values()
            for rule in system.rules
            if isinstance(weight := rule.presented.rule.weight, ComputedRuleWeight)
        ]
        if not annotated:
            return
        by_id = {computation.id: computation for computation in computations}
        visited: set[ComputationId] = set()
        for source, weight in annotated:
            operation = self.computation_signatures[weight.operation]
            body = _first_handled_call(operation.id, by_id, visited)
            if body is not None:
                self._fail(
                    source,
                    f"computed weight {operation.name!r} must be deterministic; "
                    f"{body.name!r} installs an effect handler",
                    code="qiec-deduction-rule-weight",
                )

    def _computed_rule_weights(
        self: _Elaborator, system: _System
    ) -> dict[int, ComputationSignature]:
        """Check one closed weight operation over each instantiated telescope."""
        computed = [
            (index, rule, weight)
            for index, rule in enumerate(system.rules)
            if isinstance(weight := rule.presented.rule.weight, ComputedRuleWeight)
        ]
        if not computed:
            return {}
        authored = {
            declaration.name
            for declaration in self.source.syntax.statements
            if isinstance(declaration, QiecComputationDecl)
        }
        operations: dict[int, ComputationSignature] = {}
        for index, rule, weight in computed:
            source = rule.presented.rule
            names = tuple(
                binder.name
                for binder in source.written
                if isinstance(binder, IndexBinder)
            )
            bound = {
                name
                for pattern in (*rule.premises, *rule.views)
                for name in _pattern_variables(pattern)
            }
            if len(names) != len(source.written) or not bound.issuperset(names):
                self._fail(
                    rule.presented.source,
                    f"rule {source.name!r} computed weight needs each telescope field bound by a premise",
                    code="qiec-deduction-rule-weight",
                )
            parameters = tuple(
                scalar_sort_type(binder.sort) or system.item
                for binder in source.written
                if isinstance(binder, IndexBinder)
            )
            operation = self.computation_signatures.get(weight.operation)
            if operation is None or (
                weight.operation not in authored
                or operation.telescope
                or operation.effects != EMPTY_ROW
                or operation.result != LOG_WEIGHT
                or operation.parameters != parameters
            ):
                signature = ", ".join(
                    f"{name}: "
                    + (
                        "Int"
                        if type_ == INT
                        else "String"
                        if type_ == STRING
                        else system.name("Item")
                    )
                    for name, type_ in zip(names, parameters, strict=True)
                )
                self._fail(
                    rule.presented.source,
                    f"rule {source.name!r} weight {weight.operation!r} must name an "
                    f"authored computation ({signature}) -> LogWeight !{{}} "
                    "with no static parameters",
                    code="qiec-deduction-rule-weight",
                )
            operations[index] = operation
        return operations

    def _elaborate_deduction(
        self: _Elaborator, system: _System, weighted: bool = False
    ) -> list[NamedComputation]:
        """Elaborate one deduction.

        A normalized grammar whose production probabilities a program
        supplies is elaborated a second time, ``weighted``: the
        computations that read weights (the axiom, the derivation and its
        closure, and the entry with its convergence) take one more
        argument, the table of the log-probabilities of every production
        in a group of several, and read their weights from it instead of
        the ``Param`` store. They are named ``<D>.weighted_<suffix>``
        and share the item family, the instances, the handlers, and the
        pure computations of the deduction.

        Parameters
        ----------
        system : _System
            The system.
        weighted : bool
            Whether to elaborate the weighted variant.

        Returns
        -------
        list[NamedComputation]
            Its computations.
        """
        computed_weights = self._computed_rule_weights(system)
        params = self.instances[PARAMS_INSTANCE]
        assert system.choice_cell[0] is not None and system.weight_cell[0] is not None
        # Only a log semiring reads learned weights, and only the
        # computations whose entries or rules declare one perform on
        # the parameter store.
        logged = system.semiring.log_weights
        lexical_learned = logged and any(
            entry.learnable or entry.families for entry in system.entries
        )
        rule_reads = {
            index
            for index, rule in enumerate(system.rules)
            if logged and rule.reads_weight
        }
        if system.normalized_cell[0]:
            # A normalized production's weight reads the learnable free
            # weights of its group when the group has several members.
            reading = {
                production.key
                for group in system.groups_cell[0]
                if len(group.productions) > 1
                and any(member.free for member in group.productions)
                for production in group.productions
            }
            lexical_learned = any(
                ("lexicon", index) in reading for index in range(len(system.entries))
            )
            rule_reads = {
                index
                for index, rule in enumerate(system.rules)
                if ("rule", rule.presented.index) in reading
            }
        if weighted:
            lexical_learned = False
            rule_reads.clear()
        learned = lexical_learned or any(
            index in rule_reads
            for index in (system.live if system.by_yield else range(len(system.rules)))
        )
        base = (system.choice_cell[0].entry, system.weight_cell[0].entry)
        axiom_row = EffectRow(
            entries=(*base, params.entry) if lexical_learned else base
        )
        row = EffectRow(entries=(*base, params.entry) if learned else base)
        outer = EffectRow(entries=(params.entry,) if learned else ())
        lexical_outer = EffectRow(entries=(params.entry,) if lexical_learned else ())
        assert system.settle_cell[0] is not None
        stopping = EffectRow(entries=(*outer.entries, system.settle_cell[0].entry))
        pure = EffectRow()
        extent = IndexBinder(name="n", sort=NAT)
        n = IndexVariable(name="n", sort=NAT)
        item = system.item
        carrier = system.carrier
        signatures: dict[str, ComputationSignature] = {}
        table = (
            Local(
                name="productions",
                type=tensor_type(
                    REAL, (IndexLiteral(value=len(system.table), sort=NAT),)
                ),
            )
            if weighted
            else None
        )
        threaded = (
            {
                system.name(suffix): system.name(f"weighted_{suffix}")
                for suffix in (*THREADED, "outcomes", "proofs", "boolean_outcomes")
            }
            if weighted
            else {}
        )
        if weighted:
            for deduction, interpretation in self._reindexed_queries:
                if deduction == system.decl.name:
                    threaded[member_name(interpretation, "proofs")] = member_name(
                        interpretation, "weighted_proofs"
                    )

        if weighted and not system.searched:
            for suffix in (
                "chart_first",
                "chart_step",
                *(("chart_lexicon",) if system.entries else ()),
                *(
                    f"chart_rule{i}_{p}"
                    for i, rule in enumerate(system.rules)
                    for p in range(len(rule.premises) + 1)
                ),
                *(
                    f"chart_members{i}_{p}"
                    for i, rule in enumerate(system.rules)
                    for p in range(len(rule.premises))
                    if system.quotient_cell[0] is not None
                ),
            ):
                threaded[system.name(suffix)] = system.name(f"weighted_{suffix}")

        def declare(
            name: str,
            telescope: tuple[IndexBinder, ...],
            parameters: tuple[TypeExpr, ...],
            result: TypeExpr,
            effects: EffectRow,
        ) -> ComputationSignature:
            """Register one computation's signature before any body is built.

            Parameters
            ----------
            name : str
                The computation's name.
            telescope : tuple[IndexBinder, ...]
                Its static binders.
            parameters : tuple[TypeExpr, ...]
                Its parameter types.
            result : TypeExpr
                Its result type.
            effects : EffectRow
                Its row.

            Returns
            -------
            ComputationSignature
                The registered signature: in the weighted variant, the
                one declared by the deduction for a computation that
                reads no weight, and the weighted one, taking the table
                last, for one that does.
            """
            if weighted and name not in threaded:
                signature = self.computation_signatures[name]
                signatures[name] = signature
                return signature
            if table is not None:
                parameters = (*parameters, table.type)
                signatures[name] = signatures[threaded[name]] = declare_named(
                    threaded[name], telescope, parameters, result, effects
                )
                return signatures[name]
            return declare_named(name, telescope, parameters, result, effects)

        def declare_named(
            name: str,
            telescope: tuple[IndexBinder, ...],
            parameters: tuple[TypeExpr, ...],
            result: TypeExpr,
            effects: EffectRow,
        ) -> ComputationSignature:
            """Register a signature under its own name.

            Parameters
            ----------
            name : str
                The computation's name.
            telescope : tuple[IndexBinder, ...]
                Its static binders.
            parameters : tuple[TypeExpr, ...]
                Its parameter types.
            result : TypeExpr
                Its result type.
            effects : EffectRow
                Its row.

            Returns
            -------
            ComputationSignature
                The registered signature.
            """
            identity = ComputationId.owned(
                self.source.module_name, name, "computation", name
            )
            signature = ComputationSignature(
                id=identity,
                name=name,
                telescope=telescope,
                parameters=parameters,
                result=result,
                effects=effects,
            )
            self.registry.register_computation(signature)
            self.computation_signatures[name] = signature
            signatures[name] = signature
            return signature

        eq = declare(system.name("eq"), (), (item, item), BOOL, pure)
        layout_eqs = tuple(
            (
                type_,
                layout,
                declare(
                    system.term_names(type_, f"eq{position}"),
                    (),
                    (INT, *layout, type_),
                    BOOL,
                    pure,
                ),
            )
            for type_ in (item, *(data.type for data in system.data.values()))
            for position, layout in enumerate(system.field_layouts(type_))
        )
        show = declare(system.name("show"), (), (item,), STRING, pure)
        ordered = (
            (item, *(data.type for data in system.data.values()))
            if not system.searched and system.chart_refusal() is None
            else ()
        )
        orders = tuple(
            (
                type_,
                declare(
                    system.term_names(type_, "order"), (), (type_, type_), INT, pure
                ),
            )
            for type_ in ordered
        )
        layout_orders = tuple(
            (
                type_,
                layout,
                declare(
                    system.term_names(type_, f"order{position}"),
                    (),
                    (INT, *layout, type_),
                    INT,
                    pure,
                ),
            )
            for type_ in ordered
            for position, layout in enumerate(system.field_layouts(type_))
        )
        data_eqs = tuple(
            (
                data,
                declare(
                    system.data_name(data, "eq"), (), (data.type, data.type), BOOL, pure
                ),
            )
            for data in system.data.values()
        )
        data_shows = tuple(
            (
                data,
                declare(system.data_name(data, "show"), (), (data.type,), STRING, pure),
            )
            for data in system.data.values()
        )
        goal = declare(system.name("goal"), (), (item,), BOOL, pure)
        # The operations of the weight semiring that the program names,
        # each on the carrier and folded by the deduction's own handlers.
        weight_operations = tuple(
            (
                monoid,
                declare(
                    member_name(system.decl.name, WEIGHT_SORT, operation),
                    (),
                    (carrier,) * arity,
                    carrier,
                    pure,
                ),
            )
            for operation, (monoid, arity) in WEIGHT_OPERATIONS.items()
            if not weighted
            and member_name(system.decl.name, WEIGHT_SORT, operation)
            in self.demanded_members
        )
        # The fold over the fact list, when the program names it.
        fact_fold = None if weighted else declare_fact_fold(self, system)
        failing = declare(
            system.name("fail"),
            (),
            (),
            item,
            EffectRow(entries=(system.choice_cell[0].entry,)),
        )
        tokens_type = tensor_type(STRING, (n,))
        # A schematic deduction has no chart, so it declares neither a
        # derivation nor an entry; only its certificate queries run it.
        axiom: ComputationSignature | None = None
        derive: ComputationSignature | None = None
        entry: ComputationSignature | None = None
        if system.searched:
            axiom = declare(
                system.name("axiom"),
                (extent,),
                (INT, item, tokens_type)
                if system.schema_categories_cell[0]
                else (INT, tokens_type),
                item,
                axiom_row,
            )
            repeats: tuple[TypeExpr, ...] = (INT,) if system.chained else ()
            derive = declare(
                system.name("derive"),
                (extent,),
                (INT, INT, INT, item, tokens_type)
                if system.schema_categories_cell[0]
                else (*repeats, INT, INT, tokens_type)
                if system.span_shaped_cell[0]
                else (INT, *([INT] * self._frame_width(system)), tokens_type),
                item,
                row,
            )
            if system.closes:
                declare(
                    system.name("close"),
                    (),
                    (INT, system.chain, item) if system.chained else (item,),
                    item,
                    row,
                )
            if system.chained:
                declare(system.name("count"), (), (item, system.chain), INT, pure)
                counted = product_type(carrier, INT)
                declare(
                    system.name("inside"),
                    (extent,),
                    (INT, tokens_type),
                    counted,
                    outer,
                )
                declare(
                    system.name("converge"),
                    (extent,),
                    (INT, counted, tokens_type),
                    carrier,
                    stopping,
                )
            entry = declare(
                system.name("run"), (extent,), (tokens_type,), carrier, outer
            )
        elif system.chart_refusal() is None:
            # A chart takes its axioms and their weights, or, for a system
            # with a lexicon, the sentence its lexicon reads them off.
            inputs: tuple[TypeExpr, ...] = (
                (tokens_type,)
                if system.entries
                else (tensor_type(item, (n,)), tensor_type(carrier, (n,)))
            )
            axiom = None
            chart = TypeApplication(
                constructor=self.families[system.name("Chart")].type_constructor,
                arguments=(),
            )
            # The first round reads the lexicon's weights and those of the
            # premise-free rules, and every later round the other rules'.
            first_row = (
                outer
                if lexical_learned
                or any(not system.rules[index].premises for index in rule_reads)
                else pure
            )
            round_row = (
                outer
                if any(system.rules[index].premises for index in rule_reads)
                else pure
            )
            derive = declare(
                system.name("derive"),
                (extent,),
                (chart, chart, chart, INT),
                carrier,
                EffectRow(entries=(*round_row.entries, system.settle_cell[0].entry)),
            )
            for suffix, parameters, result, effects in (
                ("chart_add", (chart, item, carrier, INT), chart, pure),
                ("chart_join", (chart, item, carrier, INT), chart, pure),
                ("chart_extend", (chart, chart), chart, pure),
                ("chart_equal", (chart, chart), BOOL, pure),
                ("chart_residual", (chart, chart), REAL, pure),
                ("chart_size", (chart,), INT, pure),
                ("chart_goal", (chart,), carrier, pure),
                (
                    ("chart_lexicon", (INT, chart, *inputs), chart, lexical_outer)
                    if system.entries
                    else ("chart_axioms", (INT, chart, *inputs), chart, pure)
                ),
                ("chart_first", inputs, chart, first_row),
                ("chart_step", (chart, chart, chart), chart, round_row),
                ("chart_plus", (carrier, carrier), carrier, pure),
                ("chart_times", (carrier, carrier), carrier, pure),
            ):
                declare(system.name(suffix), (extent,), parameters, result, effects)
            listings = () if weighted else fact_listings(self, system)
            if listings:
                # The queries over facts: a lexical system reads the
                # sentence too, and one without a lexicon iterates at
                # extent zero, so its public queries bind no extent.
                items = TypeApplication(
                    constructor=self.families[
                        system.name("WeightedItems")
                    ].type_constructor,
                    arguments=(),
                )
                public: tuple[TypeExpr, ...] = (tokens_type,) if system.entries else ()
                public_extent = (extent,) if system.entries else ()
                for suffix, telescope, parameters, result, effects in (
                    ("chart_with_facts", (extent,), (chart, items), chart, pure),
                    (
                        "chart_first_with_facts",
                        (extent,),
                        (*inputs, items),
                        chart,
                        first_row,
                    ),
                    *(
                        signature
                        for query, listing in FACT_QUERIES.items()
                        if listing in listings
                        for signature in (
                            (
                                f"chart_weighted_{listing}",
                                (extent,),
                                (chart,),
                                items,
                                pure,
                            ),
                            (
                                f"derive_{listing}",
                                (extent,),
                                (chart, chart, chart, INT),
                                items,
                                round_row,
                            ),
                            (query, public_extent, (*public, items), items, outer),
                        )
                    ),
                ):
                    declare(system.name(suffix), telescope, parameters, result, effects)
            quotient = system.quotient_cell[0]
            for rule_index, rule in enumerate(system.rules):
                for position in range(len(rule.premises) + 1):
                    declare(
                        system.name(f"chart_rule{rule_index}_{position}"),
                        (extent,),
                        (
                            *(chart, chart, chart, INT),
                            *(chart, chart, carrier, INT),
                            *((item,) * position),
                        ),
                        chart,
                        outer if rule_index in rule_reads else pure,
                    )
                    if quotient is not None and position < len(rule.premises):
                        declare(
                            system.name(f"chart_members{rule_index}_{position}"),
                            (extent,),
                            (
                                *(chart, chart, chart, INT),
                                quotient.members_type,
                                chart,
                                carrier,
                                INT,
                                carrier,
                                INT,
                                *((item,) * position),
                            ),
                            chart,
                            outer if rule_index in rule_reads else pure,
                        )
            entry = declare(
                system.name("run"),
                (extent,),
                inputs,
                carrier,
                outer,
            )
        data_depths: tuple[tuple[_DataType, ComputationSignature], ...] = ()
        if system.depth_cell[0] is not None:
            declare(system.name("depth"), (), (item,), INT, pure)
            data_depths = tuple(
                (
                    data,
                    declare(
                        system.data_name(data, "depth"), (), (data.type,), INT, pure
                    ),
                )
                for data in system.data.values()
            )
        normal_forms = tuple(
            (
                type_,
                declare(
                    system.term_names(type_, NORMAL_FORM), (), (type_,), type_, pure
                ),
            )
            for type_ in normalized_types(system)
        )
        normalizers: list[tuple[ComputationSignature, ProductionGroup]] = []
        queries: tuple[tuple[str, OutcomeQuery | None, TypeExpr], ...] = (
            (
                system.name("outcomes"),
                self._outcome_queries.get(system.decl.name),
                STRING,
            ),
            (system.name("proofs"), self._proof_queries.get(system.decl.name), INT),
            *(
                (member_name(interpretation, "proofs"), query, INT)
                for (
                    deduction,
                    interpretation,
                ), query in self._reindexed_queries.items()
                if deduction == system.decl.name
            ),
        )
        boolean = self._boolean_outcome_queries.get(system.decl.name)
        if boolean is not None:
            assert boolean.boolean_table is not None
            queries = (
                *queries,
                (system.name("boolean_outcomes"), boolean, boolean.boolean_table),
            )
        query_entries = tuple(
            (
                query,
                declare(
                    suffix,
                    (extent,),
                    (tokens_type, control, BOOL),
                    query.handler.output_type,
                    outer,
                ),
            )
            for suffix, query, control in queries
            if query is not None
        )
        linear = None if weighted else self._linear_goal_queries.get(system.decl.name)
        linear_entry = (
            None
            if linear is None
            else declare(
                system.name("linear_goal"),
                (extent,),
                (tokens_type, INT),
                LOG_WEIGHT,
                outer,
            )
        )
        if system.normalized_cell[0] and not weighted:
            for index, group in enumerate(system.groups_cell[0]):
                if len(group.productions) > 1 and any(
                    member.free for member in group.productions
                ):
                    normalizers.append(
                        (
                            declare(
                                system.name(f"lhs{index}"),
                                (),
                                (),
                                REAL,
                                EffectRow(entries=(params.entry,)),
                            ),
                            group,
                        )
                    )
        witnesses = (
            ()
            if weighted
            else witness_signatures(
                system, self._witness_queries[system.decl.name], declare
            )
        )
        context = _Context(
            self,
            system,
            signatures,
            params,
            n,
            table,
            threaded,
            computed_weights,
        )
        computations: list[NamedComputation] = [
            context.normalizer(signature, group) for signature, group in normalizers
        ]
        computations.extend(
            elaborate_outcomes(context, query, signature)
            for query, signature in query_entries
        )
        computations.extend(
            elaborate_witness(context, query, signature)
            for query, signature in witnesses
        )
        if linear is not None and linear_entry is not None:
            computations.append(elaborate_linear_goal(context, linear, linear_entry))
        if not weighted:
            computations.extend(
                (
                    context.equality(eq),
                    context.rendering(show),
                    context.goal(goal),
                    context.failure(failing),
                )
            )
            computations.extend(
                context.equality(signature, data.type) for data, signature in data_eqs
            )
            computations.extend(
                context.layout_equality(signature, type_, layout)
                for type_, layout, signature in layout_eqs
            )
            computations.extend(
                context.order(signature, type_) for type_, signature in orders
            )
            computations.extend(
                context.layout_order(signature, type_, layout)
                for type_, layout, signature in layout_orders
            )
            computations.extend(
                context.rendering(signature, data.type)
                for data, signature in data_shows
            )
            if system.depth_cell[0] is not None:
                computations.append(
                    context.depth_measure(signatures[system.name("depth")])
                )
                computations.extend(
                    context.depth_measure(signature, data.type)
                    for data, signature in data_depths
                )
            computations.extend(
                elaborate_normal_form(context, signature, type_)
                for type_, signature in normal_forms
            )
            if system.chained:
                computations.append(
                    context.chain_count(signatures[system.name("count")])
                )
        if axiom is not None:
            computations.append(context.axiom(axiom))
        if system.searched:
            assert derive is not None
            computations.append(context.derivation(derive))
        if system.closes:
            computations.append(context.closure(signatures[system.name("close")]))
        if system.handlers_cell[0] is None:
            system.handlers_cell[0] = self._deduction_handlers(system)
        handlers = system.handlers_cell[0]
        computations.extend(
            context.weight_operation(monoid, signature)
            for monoid, signature in weight_operations
        )
        if fact_fold is not None:
            computations.append(elaborate_fact_fold(context, fact_fold))
        if system.chained:
            computations.append(
                context.inside(signatures[system.name("inside")], handlers)
            )
            computations.append(
                context.convergence(signatures[system.name("converge")])
            )
        if system.searched:
            assert entry is not None
            computations.append(context.entry(entry, handlers))
        elif system.chart_refusal() is None:
            computations.extend(elaborate_chart(context))
        return computations

    def _refuse_charts(
        self: _Elaborator, system: _System, calls: tuple[LetExprCall, ...]
    ) -> None:
        """Refuse every chart query a program asks of a deduction no chart runs.

        Parameters
        ----------
        system : _System
            The deduction, which `_System.chart_refusal` refuses a chart.
        calls : tuple of LetExprCall
            The program's parse, outcome and proof queries of it.

        Raises
        ------
        QiecDiagnosticError
            If the program calls a chart query or names a chart member.
        """
        reason = system.chart_refusal()
        assert reason is not None
        for call in calls:
            self._fail(
                call,
                f"deduction {system.decl.name!r} cannot provide {call.func!r}: {reason}",
                code="qiec-program",
            )
        demanded = [
            system.name(member)
            for member in CHART_MEMBERS
            if system.name(member) in self.demanded_members
        ]
        if demanded:
            node = first_reference(self, demanded)
            self._fail(
                system.decl if node is None else node,
                f"deduction {system.decl.name!r} cannot provide {demanded[0]!r}: "
                f"{reason}",
                code="qiec-program",
            )

    def _deduction_handlers(self: _Elaborator, system: _System) -> _Handlers:
        """Declare the search, collection and settlement handlers of one deduction.

        Each is foreign and states what it computes in the declared
        semiring, which its runtime provider builds it from.

        Parameters
        ----------
        system : _System
            The system.

        Returns
        -------
        _Handlers
            The ``Search`` handler, answering the semiring sum of the
            collected weights of its shots with their number; the
            ``Weight`` handler, answering the scope's unit paired with its
            product; and the ``Settle`` handler, answering a stop's value
            when the stop certifies it.
        """
        assert system.choice_cell[0] is not None and system.weight_cell[0] is not None
        search = self.effects[SEARCH_EFFECT]
        settle = self.effects[SETTLE_EFFECT]
        weight_effect = self._prelude_effect("Weight")
        carrier = system.carrier
        shot = product_type(UNIT, carrier)
        search_name = system.name("search")
        search_handler = HandlerDef(
            id=HandlerId.owned(
                self.source.module_name, search_name, "handler", search_name
            ),
            name=search_name,
            effect=search.ref,
            clauses=(
                HandlerClauseDef(
                    operation=search.operations[0].id,
                    grade=ResumptionGrade.UNRESTRICTED,
                ),
            ),
            input_type=shot,
            output_type=product_type(carrier, INT),
            introduced=EffectRow(),
            total=True,
            implementation="foreign",
            foreign=SemiringSum(semiring=system.semiring),
        )
        collect_name = system.name("collect")
        add = next(item for item in weight_effect.operations if item.name == "add")
        collect_handler = HandlerDef(
            id=HandlerId.owned(
                self.source.module_name, collect_name, "handler", collect_name
            ),
            name=collect_name,
            effect=weight_effect.apply((carrier,)),
            clauses=(HandlerClauseDef(operation=add.id, grade=ResumptionGrade.LINEAR),),
            input_type=UNIT,
            output_type=shot,
            introduced=EffectRow(),
            total=True,
            implementation="foreign",
            foreign=SemiringProduct(semiring=system.semiring, forkable=True),
        )
        settle_name = system.name("settle")
        settle_handler = HandlerDef(
            id=HandlerId.owned(
                self.source.module_name, settle_name, "handler", settle_name
            ),
            name=settle_name,
            effect=settle.ref,
            clauses=(
                HandlerClauseDef(
                    operation=settle.operations[0].id, grade=ResumptionGrade.LINEAR
                ),
            ),
            input_type=carrier,
            output_type=carrier,
            introduced=EffectRow(),
            total=True,
            implementation="foreign",
            foreign=Settlement(semiring=system.semiring),
        )
        for handler in (search_handler, collect_handler, settle_handler):
            self.handlers[handler.name] = handler
            self.registry.register_handler(handler)
        return _Handlers(
            search=search_handler, collect=collect_handler, settle=settle_handler
        )


type _Continuation = Callable[[dict[str, Local]], Computation]


class _Context:
    """The term builders of one deduction's computations.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, for primitives, origins, and diagnostics.
    system : _System
        The system.
    signatures : dict[str, ComputationSignature]
        The deduction's computations by name.
    params : NamedEffectInstance
        The module's ``Param`` instance.
    extent : IndexVariable
        The static extent of the entry's tensor argument.
    table : Local | None
        In the weighted variant, the table of production log-weights
        every weight-reading computation takes last.
    threaded : dict[str, str]
        In the weighted variant, the weighted name of each computation
        that takes the table.
    computed_weights : dict of int to ComputationSignature or None
        Checked operations for rules with telescope-dependent weights.
    """

    def __init__(
        self,
        elaborator: _Elaborator,
        system: _System,
        signatures: dict[str, ComputationSignature],
        params: NamedEffectInstance,
        extent: IndexVariable,
        table: Local | None = None,
        threaded: dict[str, str] | None = None,
        computed_weights: dict[int, ComputationSignature] | None = None,
    ) -> None:
        self.elaborator = elaborator
        self.system = system
        self.signatures = signatures
        self.params = params
        self.extent = extent
        self.table = table
        self.threaded = dict(threaded or {})
        self.computed_weights = computed_weights or {}
        self.module = elaborator.source.module_name
        self.path: tuple[str | int, ...] = (
            ("deductions", system.decl.name)
            if table is None
            else ("deductions", system.decl.name, "weighted")
        )

    # -- term helpers ---------------------------------------------------

    def origin(self, *path: str | int) -> object:
        """A source origin beneath the deduction's path.

        Parameters
        ----------
        *path : str | int
            The path beneath it.

        Returns
        -------
        object
            The origin.
        """
        return self.elaborator._origin(
            self.system.decl, (*self.path, *path), "computation"
        )

    def primitive(self, name: str, *arguments: Value) -> Value:
        """Apply a registry primitive to scalar arguments.

        Parameters
        ----------
        name : str
            The primitive.
        *arguments : Value
            Its arguments.

        Returns
        -------
        Value
            The application.
        """
        return self.elaborator._primitive(
            name, tuple(arguments), self.system.decl, (*self.path, "primitives", name)
        )

    def call(
        self,
        name: str,
        arguments: tuple[Value, ...],
        *,
        statics: tuple[IndexTerm, ...] | None = None,
    ) -> Call:
        """Call one of the deduction's computations.

        Parameters
        ----------
        name : str
            The computation's name.
        arguments : tuple[Value, ...]
            The arguments.
        statics : tuple[IndexTerm, ...] or None
            The callee's static arguments; by default the caller's own
            binders of the same names, which pass the extent along.

        Returns
        -------
        Call
            The call, with the extent passed along when the callee
            binds one and no static arguments are given.
        """
        signature = self.signatures[name]
        if name in self.threaded or name in self.threaded.values():
            assert self.table is not None
            name = self.threaded.get(name, name)
            arguments = (*arguments, Var(local=self.table))
        if statics is None:
            statics = tuple(
                IndexVariable(name=binder.name, sort=binder.sort)
                for binder in signature.telescope
                if isinstance(binder, IndexBinder)
            )
        return Call(
            callee=signature.id,
            name=name,
            static_arguments=statics,
            arguments=arguments,
            result_type=signature.result,
            effects=signature.effects,
            origin=self.elaborator._origin(
                self.system.decl, (*self.path, "calls", name), "call"
            ),
        )

    def request(
        self,
        instance: NamedEffectInstance,
        operation: str,
        statics: tuple[TypeExpr | IndexLiteral | IndexVariable, ...],
        arguments: tuple[Value, ...],
        result: TypeExpr,
        *path: str | int,
    ) -> Perform:
        """Perform an operation on one of the deduction's instances.

        Parameters
        ----------
        instance : NamedEffectInstance
            The instance.
        operation : str
            The operation's name.
        statics : tuple[TypeExpr | IndexLiteral | IndexVariable, ...]
            The operation's static arguments.
        arguments : tuple[Value, ...]
            Its value arguments.
        result : TypeExpr
            The request's result type.
        *path : str | int
            The request's structural path beneath the deduction's.

        Returns
        -------
        Perform
            The request.
        """
        effect = self.elaborator.registry.effects[instance.entry.effect.id]
        definition = next(item for item in effect.operations if item.name == operation)
        return Perform(
            request=EffectRequest(
                instance=instance.entry.instance,
                effect=instance.entry.effect,
                operation=definition.id,
                static_arguments=statics,
                arguments=arguments,
                result_type=result,
                origin=SiteProvenance(
                    origin=self.elaborator._origin(
                        self.system.decl, (*self.path, *path), "effect-request"
                    )
                ),
            )
        )

    def choose(
        self,
        alternatives: Value,
        element: TypeExpr,
        count: IndexLiteral | IndexVariable,
        *path: str | int,
    ) -> Perform:
        """Choose among the entries of a tensor.

        Parameters
        ----------
        alternatives : Value
            A ``element[Fin count]``.
        element : TypeExpr
            The entry type.
        count : IndexLiteral | IndexVariable
            The tensor's extent.
        *path : str | int
            The request's path.

        Returns
        -------
        Perform
            The request, answered with one entry per resumption.
        """
        assert self.system.choice_cell[0] is not None
        return self.request(
            self.system.choice_cell[0],
            SEARCH_CHOOSE,
            (element, count),
            (alternatives,),
            element,
            *path,
        )

    def fail(self, result: TypeExpr, *path: str | int) -> Computation:
        """An empty choice, which no derivation continues from.

        Parameters
        ----------
        result : TypeExpr
            The type the failed computation would have produced.
        *path : str | int
            The request's path.

        Returns
        -------
        Computation
            A choice among no alternatives: a call of the deduction's
            failing computation when the type is its item type, which
            the matches reach at every constructor a pattern refuses,
            else the request itself.
        """
        if result == self.system.item and self.system.name("fail") in self.signatures:
            return self.call(self.system.name("fail"), ())
        empty = TensorValue(
            items=(),
            result_type=tensor_type(result, (IndexLiteral(value=0, sort=NAT),)),
        )
        return self.choose(empty, result, IndexLiteral(value=0, sort=NAT), *path)

    def failure(self, signature: ComputationSignature) -> NamedComputation:
        """The failing computation: an empty choice at the item type.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.

        Returns
        -------
        NamedComputation
            The computation.
        """
        empty = TensorValue(
            items=(),
            result_type=tensor_type(
                self.system.item, (IndexLiteral(value=0, sort=NAT),)
            ),
        )
        body = self.choose(
            empty, self.system.item, IndexLiteral(value=0, sort=NAT), "fail"
        )
        return self.computation(signature, (), body)

    def add_weight(self, weight: Value, *path: str | int) -> Perform:
        """Add a weight on the deduction's ``Weight`` instance.

        Parameters
        ----------
        weight : Value
            A value of the semiring's carrier.
        *path : str | int
            The request's path.

        Returns
        -------
        Perform
            The request.
        """
        assert self.system.weight_cell[0] is not None
        return self.request(
            self.system.weight_cell[0], "add", (), (weight,), UNIT, *path
        )

    def parameter(self, name: Value, *path: str | int) -> Perform:
        """Read a learned real parameter by name.

        Parameters
        ----------
        name : Value
            The parameter's name, a ``String``: a `parameter_name`, or one
            concatenated with a suffix the run computes.
        *path : str | int
            The request's path.

        Returns
        -------
        Perform
            The request, answered with a ``Real``.
        """
        return self.request(self.params, "get", (REAL,), (name,), REAL, *path)

    def parameter_name_of(self, system: _System, member: str) -> ParameterName:
        """The name of one of a deduction's learned parameters.

        Parameters
        ----------
        system : _System
            The deduction: this one, or the base whose rule weights a
            refinement's inherited rules read.
        member : str
            The parameter's path below the deduction.

        Returns
        -------
        ParameterName
            The name, owned by the deduction or by the deduction a ``share``
            ties it to.
        """
        owner = self.elaborator.site_ties().owner(system.decl.name)
        return ParameterName(owner=owner, member=member)

    def call_computation(self, name: str, arguments: tuple[Value, ...]) -> Call:
        """Call a computation of the module by name.

        Parameters
        ----------
        name : str
            The computation, declared before the deduction's bodies: a
            derived instance, or another deduction's generated computation.
        arguments : tuple[Value, ...]
            The arguments.

        Returns
        -------
        Call
            The call.
        """
        signature = self.elaborator.computation_signatures[name]
        return Call(
            callee=signature.id,
            name=name,
            static_arguments=(),
            arguments=arguments,
            result_type=signature.result,
            effects=signature.effects,
            origin=self.elaborator._origin(
                self.system.decl, (*self.path, "calls", name), "call"
            ),
        )

    def parameter_name(self, member: str) -> ParameterName:
        """The name of one of the deduction's learned parameters.

        Parameters
        ----------
        member : str
            The parameter's path below the deduction (``lex.0``,
            ``rule.app:``).

        Returns
        -------
        ParameterName
            The name, owned by the deduction (or by the deduction a
            ``share`` ties it to), so the owner's spelling is a name of the
            core rather than data.
        """
        owner = self.elaborator.site_ties().owner(self.system.decl.name)
        return ParameterName(owner=owner, member=member)

    def constructor(self, symbol: str, fields: tuple[Value, ...]) -> ConstructorValue:
        """Apply an item constructor or a data constructor by its label.

        Parameters
        ----------
        symbol : str
            The item symbol or data label.
        fields : tuple[Value, ...]
            The field values.

        Returns
        -------
        ConstructorValue
            The item, or the data value at its applied family.
        """
        return ConstructorValue(
            constructor=self.system.constructor_decl(symbol).id,
            static_arguments=(),
            fields=fields,
            result_type=self.system.constructor_type(symbol),
        )

    def case(
        self,
        scrutinee: Value,
        result: TypeExpr,
        branches: dict[str, Callable[[tuple[Local, ...]], Computation]],
        otherwise: Callable[[], Computation],
        *path: str | int,
        of: TypeExpr | None = None,
    ) -> Case:
        """Analyze an item, or a data value, by constructor.

        Parameters
        ----------
        scrutinee : Value
            The item or data value.
        result : TypeExpr
            The type every branch produces.
        branches : dict[str, Callable[[tuple[Local, ...]], Computation]]
            The bodies of the constructors matched, by symbol or label,
            each given the locals bound to the constructor's fields.
        otherwise : Callable[[], Computation]
            The body of every other constructor.
        *path : str | int
            The case's path, which the branch scopes derive from.
        of : TypeExpr or None
            The scrutinee's type: a data type, or the item type when
            omitted.

        Returns
        -------
        Case
            The complete case.
        """
        built: list[CaseBranch] = []
        constructors = self.system.term_constructors(of or self.system.item)
        for position, (symbol, constructor) in enumerate(constructors.items()):
            if symbol not in branches:
                continue
            fields = tuple(
                self.system.local(f"f{index}", type_)
                for index, type_ in enumerate(self.system.field_types(symbol))
            )
            body = branches[symbol](fields)
            built.append(
                CaseBranch(
                    constructor=constructor.id,
                    static_arguments=(),
                    fields=fields,
                    body=body,
                    scope=StaticScopeId.owned(
                        self.module,
                        declaration_of((*self.path, *path)),
                        (*self.path, *path),
                        "branch",
                        position,
                        constructor.id,
                    ),
                )
            )
        return Case(
            scrutinee=scrutinee,
            motive=CaseMotive(indices=(), result_type=result),
            branches=tuple(built),
            otherwise=None if len(built) == len(constructors) else otherwise(),
        )

    def bind(
        self,
        hint: str,
        type_: TypeExpr,
        first: Computation,
        then: Callable[[Local], Computation],
    ) -> Bind:
        """Bind a computation's result to a fresh local.

        Parameters
        ----------
        hint : str
            The local's name stem.
        type_ : TypeExpr
            The result's type.
        first : Computation
            The computation.
        then : Callable[[Local], Computation]
            The continuation, given the local.

        Returns
        -------
        Bind
            The bind.
        """
        local = self.system.local(hint, type_)
        return Bind(binder=local, first=first, then=then(local))

    def weight_of(self, real: Value | None) -> Value:
        """A weight of the semiring's carrier from a real log weight.

        Parameters
        ----------
        real : Value | None
            The log weight as a ``Real``, or ``None`` for the semiring's
            multiplicative identity.

        Returns
        -------
        Value
            The log weight itself when the semiring's elements are log
            weights; otherwise the semiring's unit, since a semiring of
            other elements has no element a learned log weight stands
            for.
        """
        semiring = self.system.semiring
        if semiring.log_weights and real is not None:
            return self.primitive("as_weight", real)
        return self.element(semiring.unit())

    def element(self, value: KernelValue) -> Value:
        """A constant element of the semiring's carrier.

        Parameters
        ----------
        value : KernelValue
            The element, a scalar of the carrier.

        Returns
        -------
        Value
            A literal of the carrier. A log weight is a real read as a
            weight, and a real that is not finite, which has no literal,
            is the logarithm of the empty sum or its negation.
        """
        carrier = self.system.carrier
        if carrier not in (LOG_WEIGHT, REAL):
            return LiteralValue(value=value, type=carrier)
        assert isinstance(value, float)
        real: Value = LiteralValue(value=value, type=REAL)
        if math.isinf(value):
            real = Reduction(
                operator="logsumexp",
                value=TensorValue(
                    items=(),
                    result_type=tensor_type(REAL, (IndexLiteral(value=0, sort=NAT),)),
                ),
                result_type=REAL,
            )
            if value > 0:
                real = self.primitive("neg_real", real)
        if carrier == LOG_WEIGHT:
            return self.primitive("as_weight", real)
        return real

    def real_of(self, weight: Value) -> Value:
        """The real number an element of the carrier is, for comparing two.

        Parameters
        ----------
        weight : Value
            An element of the carrier.

        Returns
        -------
        Value
            A ``Real``: the log weight's value, the real itself, or the
            count or truth value as a real.
        """
        carrier = self.system.carrier
        if carrier == LOG_WEIGHT:
            return self.primitive("weight_value", weight)
        if carrier == INT:
            return self.primitive("int_to_real", weight)
        if carrier == BOOL:
            return self.primitive("bool_to_real", weight)
        return weight

    def same_weight(self, left: Value, right: Value) -> Value:
        """Whether two elements of the carrier are equal.

        Parameters
        ----------
        left : Value
            An element.
        right : Value
            Another.

        Returns
        -------
        Value
            The comparison, a ``Bool``, exact on every carrier.
        """
        carrier = self.system.carrier
        if carrier == INT:
            return self.primitive("eq_int", left, right)
        if carrier == BOOL:
            return self.primitive("eq_bool", left, right)
        return self.primitive("eq_real", self.real_of(left), self.real_of(right))

    def within_tolerance(self, left: Value, right: Value) -> Value:
        """Whether two elements agree exactly or within the declared tolerance.

        Parameters
        ----------
        left : Value
            An element.
        right : Value
            Another.

        Returns
        -------
        Value
            A ``Bool``. A carrier with exact arithmetic compares exactly.
        """
        same = self.same_weight(left, right)
        tolerance = self.system.tolerance_cell[0]
        if self.system.semiring.exact or not tolerance:
            return same
        return self.primitive(
            "or",
            same,
            self.primitive(
                "le_real",
                self.residual(left, right),
                LiteralValue(value=tolerance, type=REAL),
            ),
        )

    def residual(self, left: Value, right: Value) -> Value:
        """The distance of two elements, the diagnostic of a stop.

        Parameters
        ----------
        left : Value
            An element.
        right : Value
            Another.

        Returns
        -------
        Value
            ``|left - right|`` as a ``Real``; zero when both are equal,
            so that two equal infinities are at distance zero.
        """
        return self.primitive(
            "select_real",
            self.same_weight(left, right),
            LiteralValue(value=0.0, type=REAL),
            self.primitive(
                "abs_real",
                self.primitive("sub_real", self.real_of(left), self.real_of(right)),
            ),
        )

    # -- equality, rendering, goal --------------------------------------

    def equality(
        self, signature: ComputationSignature, of: TypeExpr | None = None
    ) -> NamedComputation:
        """Structural equality of two items, or of two data values.

        Two values are equal exactly when they are built by the same
        constructor from equal fields. A bound variable is held
        canonically numbered, so equal terms with binders are built
        alike. The left value is analyzed here, and its constructor's
        position and fields are passed with the right value to the
        comparison of their field types, which every constructor with
        those field types shares; the generated code thus grows with the
        constructors times their distinct field type lists, and a
        comparison analyzes each value once per level.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.
        of : TypeExpr or None
            The data type compared, or the item type when omitted.

        Returns
        -------
        NamedComputation
            The computation.
        """
        system = self.system
        compared = of or system.item
        left = Local(name="left", type=compared)
        right = Local(name="right", type=compared)
        layouts = system.field_layouts(compared)

        def compare(
            position: int, symbol: str
        ) -> Callable[[tuple[Local, ...]], Computation]:
            """The branch of one constructor of the left value.

            Parameters
            ----------
            position : int
                The constructor's position in the family.
            symbol : str
                The constructor's symbol or label.

            Returns
            -------
            Callable[[tuple[Local, ...]], Computation]
                The branch body builder.
            """
            layout = layouts.index(tuple(system.field_types(symbol)))
            return lambda fields: self.call(
                system.term_names(compared, f"eq{layout}"),
                (
                    _int(position),
                    *(Var(local=field) for field in fields),
                    Var(local=right),
                ),
            )

        body = self.case(
            Var(local=left),
            BOOL,
            {
                symbol: compare(position, symbol)
                for position, symbol in enumerate(system.term_constructors(compared))
            },
            lambda: Return(value=LiteralValue(value=False, type=BOOL)),
            *self.term_path("eq", compared),
            of=compared,
        )
        return self.computation(signature, (left, right), body)

    def layout_equality(
        self,
        signature: ComputationSignature,
        compared: TypeExpr,
        layout: tuple[TypeExpr, ...],
    ) -> NamedComputation:
        """Whether a value is built by a given constructor from given fields.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.
        compared : TypeExpr
            The item type or a data type.
        layout : tuple of TypeExpr
            The field types of the given constructor.

        Returns
        -------
        NamedComputation
            The computation over the constructor's position in its family,
            its fields, and the value: ``false`` for a value whose
            constructor has other field types, and otherwise whether the
            positions agree and every field does, integers and strings by
            value and every other field by its own type's equality,
            stopping at the first that differs.
        """
        system = self.system
        wanted = Local(name="position", type=INT)
        ours = tuple(
            Local(name=f"field{index}", type=type_)
            for index, type_ in enumerate(layout)
        )
        value = Local(name="value", type=compared)

        def false() -> Computation:
            """Answer that the two values differ.

            Returns
            -------
            Computation
                ``false``.
            """
            return Return(value=LiteralValue(value=False, type=BOOL))

        def fields_equal(theirs: tuple[Local, ...], index: int) -> Computation:
            """Compare the fields from an index on.

            Parameters
            ----------
            theirs : tuple[Local, ...]
                The value's fields.
            index : int
                The next field.

            Returns
            -------
            Computation
                ``true`` when every remaining field is equal.
            """
            if index == len(ours):
                return Return(value=LiteralValue(value=True, type=BOOL))
            return self.bind(
                "same",
                BOOL,
                self.same_term(
                    Var(local=ours[index]), Var(local=theirs[index]), layout[index]
                ),
                lambda same: If(
                    condition=Var(local=same),
                    then=fields_equal(theirs, index + 1),
                    otherwise=false(),
                ),
            )

        def against(position: int) -> Callable[[tuple[Local, ...]], Computation]:
            """The branch of one constructor with the given field types.

            Parameters
            ----------
            position : int
                The constructor's position in the family.

            Returns
            -------
            Callable[[tuple[Local, ...]], Computation]
                The branch body builder.
            """
            return lambda theirs: If(
                condition=self.primitive("eq_int", Var(local=wanted), _int(position)),
                then=fields_equal(theirs, 0),
                otherwise=false(),
            )

        body = self.case(
            Var(local=value),
            BOOL,
            {
                symbol: against(position)
                for position, symbol in enumerate(system.term_constructors(compared))
                if tuple(system.field_types(symbol)) == layout
            },
            false,
            *self.term_path("eq", compared),
            system.field_layouts(compared).index(layout),
            of=compared,
        )
        return self.computation(signature, (wanted, *ours, value), body)

    def order(
        self, signature: ComputationSignature, compared: TypeExpr
    ) -> NamedComputation:
        """The structural order of two items, or of two data values.

        Constructors compare by their position in the family, and values of
        one constructor by their fields from left to right: integers by
        value, strings by code point, and items and data values by their own
        structural order. Two values are at the same place exactly when they
        are equal (`equality`). The code is shared between constructors as
        the equality's is.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.
        compared : TypeExpr
            The item type or a data type.

        Returns
        -------
        NamedComputation
            The computation, ``-1``, ``0`` or ``1`` as the first value
            precedes, equals or follows the second.
        """
        system = self.system
        left = Local(name="left", type=compared)
        right = Local(name="right", type=compared)
        layouts = system.field_layouts(compared)

        def compare(
            position: int, symbol: str
        ) -> Callable[[tuple[Local, ...]], Computation]:
            """The branch of one constructor of the left value.

            Parameters
            ----------
            position : int
                The constructor's position in the family.
            symbol : str
                The constructor's symbol or label.

            Returns
            -------
            Callable[[tuple[Local, ...]], Computation]
                The branch body builder.
            """
            layout = layouts.index(tuple(system.field_types(symbol)))
            return lambda fields: self.call(
                system.term_names(compared, f"order{layout}"),
                (
                    _int(position),
                    *(Var(local=field) for field in fields),
                    Var(local=right),
                ),
            )

        body = self.case(
            Var(local=left),
            INT,
            {
                symbol: compare(position, symbol)
                for position, symbol in enumerate(system.term_constructors(compared))
            },
            lambda: Return(value=_int(0)),
            *self.term_path("order", compared),
            of=compared,
        )
        return self.computation(signature, (left, right), body)

    def layout_order(
        self,
        signature: ComputationSignature,
        compared: TypeExpr,
        layout: tuple[TypeExpr, ...],
    ) -> NamedComputation:
        """How a constructor's application to given fields compares with a value.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.
        compared : TypeExpr
            The item type or a data type.
        layout : tuple of TypeExpr
            The field types of the given constructor.

        Returns
        -------
        NamedComputation
            The computation over the constructor's position in its family,
            its fields, and the value.
        """
        system = self.system
        wanted = Local(name="position", type=INT)
        ours = tuple(
            Local(name=f"field{index}", type=type_)
            for index, type_ in enumerate(layout)
        )
        value = Local(name="value", type=compared)

        def integers(left: Value, right: Value) -> Computation:
            """Compare two integers.

            Parameters
            ----------
            left, right : Value
                The integers.

            Returns
            -------
            Computation
                ``-1``, ``0`` or ``1``.
            """
            return If(
                condition=self.primitive("lt_int", left, right),
                then=Return(value=_int(-1)),
                otherwise=If(
                    condition=self.primitive("gt_int", left, right),
                    then=Return(value=_int(1)),
                    otherwise=Return(value=_int(0)),
                ),
            )

        def field_order(index: int, theirs: Local) -> Computation:
            """Compare one field.

            Parameters
            ----------
            index : int
                The field.
            theirs : Local
                The value's field.

            Returns
            -------
            Computation
                ``-1``, ``0`` or ``1``.
            """
            left, right = Var(local=ours[index]), Var(local=theirs)
            if layout[index] == INT:
                return integers(left, right)
            if layout[index] == STRING:
                return Return(value=self.primitive("string_compare", left, right))
            return self.call(system.term_names(layout[index], "order"), (left, right))

        def fields_order(theirs: tuple[Local, ...], index: int) -> Computation:
            """Compare the fields from an index on.

            Parameters
            ----------
            theirs : tuple[Local, ...]
                The value's fields.
            index : int
                The next field.

            Returns
            -------
            Computation
                The order of the first fields that differ, or ``0``.
            """
            if index == len(ours):
                return Return(value=_int(0))
            if index == len(ours) - 1:
                return field_order(index, theirs[index])
            return self.bind(
                "first",
                INT,
                field_order(index, theirs[index]),
                lambda first: If(
                    condition=self.primitive("eq_int", Var(local=first), _int(0)),
                    then=fields_order(theirs, index + 1),
                    otherwise=Return(value=Var(local=first)),
                ),
            )

        def against(
            position: int, alike: bool
        ) -> Callable[[tuple[Local, ...]], Computation]:
            """The branch of one constructor of the value.

            Parameters
            ----------
            position : int
                The constructor's position in the family.
            alike : bool
                Whether it has the given field types.

            Returns
            -------
            Callable[[tuple[Local, ...]], Computation]
                The branch body builder.
            """
            by_position = integers(Var(local=wanted), _int(position))
            if not alike:
                return lambda _theirs: by_position
            return lambda theirs: If(
                condition=self.primitive("eq_int", Var(local=wanted), _int(position)),
                then=fields_order(theirs, 0),
                otherwise=by_position,
            )

        body = self.case(
            Var(local=value),
            INT,
            {
                symbol: against(position, tuple(system.field_types(symbol)) == layout)
                for position, symbol in enumerate(system.term_constructors(compared))
            },
            lambda: Return(value=_int(0)),
            *self.term_path("order", compared),
            system.field_layouts(compared).index(layout),
            of=compared,
        )
        return self.computation(signature, (wanted, *ours, value), body)

    def rendering(
        self, signature: ComputationSignature, of: TypeExpr | None = None
    ) -> NamedComputation:
        """Render an item or a data value as the text the classic engine keys by.

        Each constructor writes its symbol or label and its fields in
        order, integers in decimal, strings quoted with their quotes and
        backslashes escaped, and every other field by its own type's
        rendering, so the rendering is injective on each type.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.
        of : TypeExpr or None
            The data type rendered, or the item type when omitted.

        Returns
        -------
        NamedComputation
            The computation.
        """
        rendered_type = of or self.system.item
        item = Local(name="item", type=rendered_type)

        def render(symbol: str) -> Callable[[tuple[Local, ...]], Computation]:
            """The branch rendering one constructor.

            Parameters
            ----------
            symbol : str
                The constructor's symbol.

            Returns
            -------
            Callable[[tuple[Local, ...]], Computation]
                The branch body builder.
            """

            def body(fields: tuple[Local, ...]) -> Computation:
                """Render the constructor applied to its fields.

                Parameters
                ----------
                fields : tuple[Local, ...]
                    The fields.

                Returns
                -------
                Computation
                    The text.
                """
                if not fields:
                    return Return(value=_string(symbol))

                def piece(position: int, rendered: list[Value]) -> Computation:
                    """Render the fields from a position on, then join.

                    Parameters
                    ----------
                    position : int
                        The next field.
                    rendered : list[Value]
                        The fields rendered so far.

                    Returns
                    -------
                    Computation
                        The text.
                    """
                    if position == len(fields):
                        text: Value = _string(f"{symbol}(")
                        for index, part in enumerate(rendered):
                            if index:
                                text = self.primitive("concat", text, _string(","))
                            text = self.primitive("concat", text, part)
                        return Return(
                            value=self.primitive("concat", text, _string(")"))
                        )
                    return self.shown(
                        fields[position],
                        lambda text: piece(position + 1, [*rendered, text]),
                    )

                return piece(0, [])

            return body

        body = self.case(
            Var(local=item),
            STRING,
            {
                symbol: render(symbol)
                for symbol in self.system.term_constructors(rendered_type)
            },
            lambda: Return(value=_string("")),
            *self.term_path("show", rendered_type),
            of=rendered_type,
        )
        return self.computation(signature, (item,), body)

    def goal(self, signature: ComputationSignature) -> NamedComputation:
        """Whether an item is a goal: the start symbol as the engine reads it.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.

        Returns
        -------
        NamedComputation
            The computation: every item is a goal without a start
            symbol; with one, the atom itself, an item headed by it, or
            a span whose category is that atom.
        """
        item = Local(name="item", type=self.system.item)
        start = self.system.start

        def yes() -> Computation:
            """Answer that the item is a goal.

            Returns
            -------
            Computation
                ``true``.
            """
            return Return(value=LiteralValue(value=True, type=BOOL))

        def no() -> Computation:
            """Answer that the item is not a goal.

            Returns
            -------
            Computation
                ``false``.
            """
            return Return(value=LiteralValue(value=False, type=BOOL))

        if start is None:
            return self.computation(signature, (item,), yes())
        branches: dict[str, Callable[[tuple[Local, ...]], Computation]] = {}
        if start in self.system.constructors:
            branches[start] = lambda fields: yes()
        if (
            _reads_chart_spans(self.system)
            and start in self.system.constructors
            and not self.system.constructors[start].fields
        ):
            branches[SPAN] = lambda fields: self.case(
                Var(local=fields[2]),
                BOOL,
                {start: lambda inner: yes()},
                no,
                "goal",
                "category",
            )
        body = self.case(Var(local=item), BOOL, branches, no, "goal")
        return self.computation(signature, (item,), body)

    # -- axioms ---------------------------------------------------------

    def lexical_item(self, index: int, position: Value) -> ConstructorValue:
        """The span a lexicon entry yields at a position.

        Parameters
        ----------
        index : int
            The entry's index.
        position : Value
            The token's position, an ``Int``.

        Returns
        -------
        ConstructorValue
            ``span(position, position + 1, category)``, with the entry's
            logical form when the system's spans carry one.
        """
        entry = self.system.entries[index]
        fields: list[Value] = [
            position,
            self.primitive("add_int", position, _int(1)),
            self.ground(entry.category),
        ]
        if self.system.uses_forms_cell[0]:
            assert entry.form is not None
            fields.append(self.ground(entry.form))
        return self.constructor(SPAN, tuple(fields))

    def entry_weight(
        self, index: int, entry: _Entry, then: Callable[[Value], Computation]
    ) -> Computation:
        """Read a lexicon entry's weight, then continue with it.

        Parameters
        ----------
        index : int
            The entry's index.
        entry : _Entry
            The entry.
        then : Callable[[Value], Computation]
            What to run with the weight, an element of the carrier.

        Returns
        -------
        Computation
            The reads: the production's weight of a normalized system, the
            learned log weight of a learnable entry under a log semiring,
            or the unit.
        """
        if self.system.normalized_cell[0]:
            return self.production_weight(("lexicon", index), then)
        if not self.system.semiring.log_weights:
            return then(self.weight_of(None))
        members = [f"lex.{index}"] if entry.learnable else []
        members.extend(f"family.{family}" for family in entry.families)
        if not members:
            return then(self.weight_of(None))

        def read(position: int, total: Value | None) -> Computation:
            """Read the entry's learned weights from a position on, summed.

            Parameters
            ----------
            position : int
                The next weight to read.
            total : Value | None
                The log weights read so far, summed.

            Returns
            -------
            Computation
                The reads, innermost the continuation with the total.
            """
            if position == len(members):
                assert total is not None
                return then(self.weight_of(total))
            return self.bind(
                "weight",
                REAL,
                self.parameter(
                    self.parameter_name(members[position]),
                    "lexicon",
                    index,
                    "parameter",
                    *((position,) if position else ()),
                ),
                lambda real: read(
                    position + 1,
                    Var(local=real)
                    if total is None
                    else self.primitive("add_real", total, Var(local=real)),
                ),
            )

        return read(0, None)

    def axiom(self, signature: ComputationSignature) -> NamedComputation:
        """The lexical items a token yields at a position.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.

        Returns
        -------
        NamedComputation
            The computation, choosing among the entries whose word is
            the token and adding the entry's weight.
        """
        if self.system.schema_categories_cell[0]:
            return self.schema_axiom(signature)
        position = Local(name="position", type=INT)
        tokens = Local(name="tokens", type=signature.parameters[1])
        entries = self.system.entries
        token = self.system.local("token", STRING)
        axioms = tuple(range(len(entries)))
        alternatives = TensorValue(
            items=tuple(_int(index) for index in axioms),
            result_type=tensor_type(INT, (IndexLiteral(value=len(axioms), sort=NAT),)),
        )

        def entry_body(index: int, entry: _Entry) -> Computation:
            """The item one entry yields, once its word matches.

            Parameters
            ----------
            index : int
                The entry's index.
            entry : _Entry
                The entry.

            Returns
            -------
            Computation
                Add the entry's weight and return its span.
            """
            result = Return(value=self.lexical_item(index, Var(local=position)))

            def weighted(weight: Value) -> Computation:
                """Add a weight, then answer the span.

                Parameters
                ----------
                weight : Value
                    The weight.

                Returns
                -------
                Computation
                    The sequence.
                """
                return Bind(
                    binder=self.system.local("added", UNIT),
                    first=self.add_weight(weight, "lexicon", index, "weight"),
                    then=result,
                )

            return self.entry_weight(index, entry, weighted)

        def matched_entry(index: int) -> Computation:
            entry = entries[index]
            return If(
                condition=self.primitive(
                    "eq_string", Var(local=token), _string(entry.word)
                ),
                then=entry_body(index, entry),
                otherwise=self.fail(self.system.item, "lexicon", index, "mismatch"),
            )

        body = Bind(
            binder=token,
            first=Return(
                value=Gather(
                    value=Var(local=tokens),
                    index=Var(local=position),
                    result_type=STRING,
                )
            ),
            then=self.bind(
                "entry",
                INT,
                self.choose(
                    alternatives,
                    INT,
                    IndexLiteral(value=len(axioms), sort=NAT),
                    "lexicon",
                    "choose",
                ),
                lambda chosen: self._choice_dispatch(
                    chosen,
                    len(entries),
                    matched_entry,
                    lambda: self.fail(self.system.item, "lexicon", "none"),
                ),
            ),
        )
        return self.computation(signature, (position, tokens), body)

    def schema_axiom(self, signature: ComputationSignature) -> NamedComputation:
        """Build a schema parser's lexical item at an expected category.

        Parameters
        ----------
        signature : ComputationSignature
            The axiom computation's registered signature.

        Returns
        -------
        NamedComputation
            The lexical axiom computation.
        """
        system = self.system
        position = Local(name="position", type=INT)
        expected = Local(name="expected", type=system.item)
        tokens = Local(name="tokens", type=signature.parameters[2])
        token = system.local("token", STRING)
        count = len(system.schema_categories_cell[0])

        def token_body(token_index: int, category_index: int) -> Computation:
            """Add one lexical-table cell and return its span."""
            span = self.constructor(
                SPAN,
                (
                    Var(local=position),
                    self.primitive("add_int", Var(local=position), _int(1)),
                    Var(local=expected),
                ),
            )
            flat_index = token_index * count + category_index

            def weighted(weight: Value) -> Computation:
                """Add the lexical weight and return its span."""
                return Bind(
                    binder=system.local("added", UNIT),
                    first=self.add_weight(
                        weight,
                        "lexicon",
                        flat_index,
                        "weight",
                    ),
                    then=Return(value=span),
                )

            return self.bind(
                "weight",
                REAL,
                self.parameter(
                    self.parameter_name(f"lex.{flat_index}"),
                    "lexicon",
                    flat_index,
                    "parameter",
                ),
                lambda real: weighted(self.weight_of(Var(local=real))),
            )

        def word(token_index: int, category_index: int) -> Computation:
            """Dispatch the observed token for one expected category."""
            if token_index == len(system.schema_words_cell[0]):
                return self.fail(system.item, "lexicon", "token", "none")
            return If(
                condition=self.primitive(
                    "eq_string",
                    Var(local=token),
                    _string(system.schema_words_cell[0][token_index]),
                ),
                then=token_body(token_index, category_index),
                otherwise=word(token_index + 1, category_index),
            )

        def category(index: int) -> Computation:
            """Dispatch the expected category against the finite algebra."""
            if index == count:
                return self.fail(system.item, "lexicon", "category", "none")
            return self.bind(
                "same",
                BOOL,
                self.call(
                    system.name("eq"),
                    (
                        Var(local=expected),
                        self.ground(system.schema_categories_cell[0][index]),
                    ),
                ),
                lambda same: If(
                    condition=Var(local=same),
                    then=Bind(
                        binder=token,
                        first=Return(
                            value=Gather(
                                value=Var(local=tokens),
                                index=Var(local=position),
                                result_type=STRING,
                            )
                        ),
                        then=word(0, index),
                    ),
                    otherwise=category(index + 1),
                ),
            )

        return self.computation(
            signature,
            (position, expected, tokens),
            category(0),
        )

    def ground(self, pattern: Pattern) -> Value:
        """The item a ground pattern denotes.

        Parameters
        ----------
        pattern : Pattern
            A pattern without variables.

        Returns
        -------
        Value
            The item, or the integer for a literal.
        """
        return self.instantiate(pattern, {})

    def instantiate(self, pattern: Pattern, bindings: dict[str, Local]) -> Value:
        """The value a pattern denotes under bindings.

        Parameters
        ----------
        pattern : Pattern
            The pattern.
        bindings : dict[str, Local]
            The variables' values.

        Returns
        -------
        Value
            The item, or the integer for a literal or an integer
            variable; an instantiation is the value `computed` bound for
            it.
        """
        if isinstance(pattern, _Atom):
            return self.constructor(pattern.name, ())
        if isinstance(pattern, _Wild):
            return Var(local=bindings[pattern.name])
        if isinstance(pattern, _Lit):
            return _int(pattern.value)
        if isinstance(pattern, _Offset):
            return self.primitive(
                "add_int", Var(local=bindings[pattern.variable]), _int(pattern.offset)
            )
        if isinstance(pattern, _Text):
            return _string(pattern.value)
        if isinstance(pattern, _Bound):
            return self.constructor(BOUND, (_int(pattern.index),))
        if isinstance(pattern, _Inst):
            # `computed` binds every instantiation of a pattern before it is
            # built.
            return Var(local=bindings[pattern.key])
        return self.constructor(
            pattern.symbol,
            tuple(self.instantiate(argument, bindings) for argument in pattern.args),
        )

    # -- matching -------------------------------------------------------

    def match(
        self,
        value: Local,
        pattern: Pattern,
        bindings: dict[str, Local],
        result: TypeExpr,
        continue_with: _Continuation,
        *path: str | int,
        failed: Callable[[], Computation] | None = None,
    ) -> Computation:
        """Match a value against a pattern, continuing with the bindings.

        Parameters
        ----------
        value : Local
            The value, an item or an integer as the pattern's slot says.
        pattern : Pattern
            The pattern.
        bindings : dict[str, Local]
            The variables bound so far.
        result : TypeExpr
            The type the continuation produces, which a failed match
            produces by an empty choice.
        continue_with : _Continuation
            What to run once the pattern matches, given the bindings.
        *path : str | int
            The match's path.

        failed : Callable[[], Computation] | None
            The deterministic failure continuation, or an empty search choice.

        Returns
        -------
        Computation
            The match.
        """
        failure = failed or (lambda: self.fail(result, *path, "match"))
        if isinstance(pattern, _Inst):
            return self.match_instantiation(
                value, pattern, bindings, result, continue_with, failure, *path
            )
        if isinstance(pattern, _Wild):
            bound = bindings.get(pattern.name)
            if bound is None:
                return continue_with({**bindings, pattern.name: value})
            if value.type == INT:
                condition = self.primitive("eq_int", Var(local=bound), Var(local=value))
                return If(
                    condition=condition,
                    then=continue_with(bindings),
                    otherwise=failure(),
                )
            return self.bind(
                "same",
                BOOL,
                self.same_term(Var(local=bound), Var(local=value), value.type),
                lambda same: If(
                    condition=Var(local=same),
                    then=continue_with(bindings),
                    otherwise=failure(),
                ),
            )
        if isinstance(pattern, _Lit):
            return If(
                condition=self.primitive(
                    "eq_int", Var(local=value), _int(pattern.value)
                ),
                then=continue_with(bindings),
                otherwise=failure(),
            )
        if isinstance(pattern, _Offset):
            bound = bindings.get(pattern.variable)
            if bound is not None:
                return If(
                    condition=self.primitive(
                        "eq_int",
                        self.primitive(
                            "add_int", Var(local=bound), _int(pattern.offset)
                        ),
                        Var(local=value),
                    ),
                    then=continue_with(bindings),
                    otherwise=failure(),
                )
            return If(
                condition=self.primitive(
                    "le_int", _int(pattern.offset), Var(local=value)
                ),
                then=self.bind(
                    "less",
                    INT,
                    Return(
                        value=self.primitive(
                            "sub_int", Var(local=value), _int(pattern.offset)
                        )
                    ),
                    lambda less: continue_with({**bindings, pattern.variable: less}),
                ),
                otherwise=failure(),
            )
        if isinstance(pattern, _Text):
            return If(
                condition=self.primitive(
                    "eq_string", Var(local=value), _string(pattern.value)
                ),
                then=continue_with(bindings),
                otherwise=failure(),
            )
        if isinstance(pattern, _Bound):
            return self.case(
                Var(local=value),
                result,
                {
                    BOUND: lambda fields: If(
                        condition=self.primitive(
                            "eq_int", Var(local=fields[0]), _int(pattern.index)
                        ),
                        then=continue_with(bindings),
                        otherwise=failure(),
                    )
                },
                lambda: failure(),
                *path,
                "bound",
            )
        symbol = pattern.name if isinstance(pattern, _Atom) else pattern.symbol
        arguments = () if isinstance(pattern, _Atom) else pattern.args

        def fields_matched(fields: tuple[Local, ...]) -> Computation:
            """Match the constructor's fields in order.

            Parameters
            ----------
            fields : tuple[Local, ...]
                The fields.

            Returns
            -------
            Computation
                The matches, innermost the continuation.
            """

            def step(position: int, current: dict[str, Local]) -> Computation:
                """Match the fields from a position on.

                Parameters
                ----------
                position : int
                    The next field.
                current : dict[str, Local]
                    The bindings so far.

                Returns
                -------
                Computation
                    The match from that field on.
                """
                if position == len(fields):
                    return continue_with(current)
                return self.match(
                    fields[position],
                    arguments[position],
                    current,
                    result,
                    lambda extended: step(position + 1, extended),
                    *path,
                    position,
                    failed=failed,
                )

            return step(0, bindings)

        return self.case(
            Var(local=value),
            result,
            {symbol: fields_matched},
            lambda: failure(),
            *path,
            symbol,
            of=value.type,
        )

    # -- terms of a syntax ----------------------------------------------

    def syntax_sort(self, type_: TypeExpr) -> tuple[SignatureOperations, str]:
        """The signature and sort of a data type a syntax declares.

        Parameters
        ----------
        type_ : TypeExpr
            A data type of the deduction.

        Returns
        -------
        tuple[SignatureOperations, str]
            The generated operations of the signature and the sort.

        Raises
        ------
        KernelError
            If no signature with binders declares the type.
        """
        for structural in self.elaborator._structural_signatures.values():
            families, operations = structural.families, structural.operations
            if families is None or operations is None or not operations.binding:
                continue
            for sort, family in families.families.items():
                if (
                    isinstance(type_, TypeApplication)
                    and family.type_constructor == type_.constructor
                ):
                    return operations, sort
        raise KernelError(
            phrase(
                f"deduction {self.system.decl.name!r} instantiates a term of ",
                mention_static(type_),
                ", which no syntax with binders declares",
            ),
            "qiec-type",
        )

    def operation(self, name: str, *arguments: Value) -> Call:
        """Call a generated operation of a syntax.

        Parameters
        ----------
        name : str
            The operation, ``Sig.S.shift`` say.
        *arguments : Value
            Its arguments.

        Returns
        -------
        Call
            The call.
        """
        signature = self.elaborator.computation_signatures[name]
        return Call(
            callee=signature.id,
            name=name,
            static_arguments=(),
            arguments=arguments,
            result_type=signature.result,
            effects=signature.effects,
            origin=self.elaborator._origin(
                self.system.decl, (*self.path, "calls", name), "call"
            ),
        )

    def parameter_sort(self, label: str) -> tuple[TypeExpr, str]:
        """The type and sort of the variables a parameter label constructs.

        Parameters
        ----------
        label : str
            The label of a variable constructor.

        Returns
        -------
        tuple[TypeExpr, str]
            The data type of its terms and its sort in the syntax.
        """
        type_ = self.system.data[self.system.data_labels[label]].type
        return type_, self.syntax_sort(type_)[1]

    def spaces(self, operations: SignatureOperations) -> dict[str, int]:
        """The variable space of each variable sort of a syntax.

        Parameters
        ----------
        operations : SignatureOperations
            The syntax's operations.

        Returns
        -------
        dict[str, int]
            The position of each of its variable sorts among those of the
            deduction's data (`quivers.dsl.deduction_data.variable_sorts`).
        """
        order = variable_sorts(self.system.decl.data)
        signature = operations.signature
        return {
            sort: order.index(member_name(signature.owner(sort), sort))
            for sort in signature.variable_sorts
        }

    def shifted(
        self, term: Value, type_: TypeExpr, steps: Sequence[tuple[str, Value, Value]]
    ) -> Computation:
        """Shift the variables of several sorts in a term, one sort after another.

        Parameters
        ----------
        term : Value
            The term.
        type_ : TypeExpr
            Its type.
        steps : Sequence[tuple[str, Value, Value]]
            The variable sort, cutoff and amount of each shift. Shifts of
            different sorts act on different indices, so their order does
            not matter.

        Returns
        -------
        Computation
            The shifted term.
        """
        if not steps:
            return Return(value=term)
        operations, sort = self.syntax_sort(type_)
        (variable, cutoff, amount), *rest = steps
        shift = self.operation(
            operations.op(sort, "shift", variable), term, cutoff, amount
        )
        if not rest:
            return shift
        return self.bind(
            "shifted",
            type_,
            shift,
            lambda moved: self.shifted(Var(local=moved), type_, rest),
        )

    def instantiation(
        self, pattern: _Inst, body: Local, bindings: dict[str, Local]
    ) -> Computation:
        """Compute an instantiation from its body and its values.

        The body's variables outside its parameters are weakened past the
        ``depth`` variables around the occurrence, and each parameter,
        innermost first, is replaced by its value, weakened past the
        parameters still inside it. Each variable sort is counted on its
        own.

        Parameters
        ----------
        pattern : _Inst
            The instantiation.
        body : Local
            The body's value.
        bindings : dict[str, Local]
            The bindings, which fix every variable of the values.

        Returns
        -------
        Computation
            The instantiated term.
        """
        operations, sort = self.syntax_sort(body.type)
        count = len(pattern.values)
        sorts = [self.parameter_sort(label)[1] for label in pattern.parameters]
        outer = [
            (variable, _int(sorts.count(variable)), _int(pattern.depth[space]))
            for variable, space in self.spaces(operations).items()
            if pattern.depth[space]
        ]
        steps: list[Callable[[Value], Computation]] = []
        if outer:
            steps.append(lambda term: self.shifted(term, body.type, outer))
        for position in reversed(range(count)):
            value = self.instantiate(pattern.values[position], bindings)
            value_type, value_sort = self.parameter_sort(pattern.parameters[position])

            def substituted(
                term: Value,
                value: Value = value,
                value_type: TypeExpr = value_type,
                value_sort: str = value_sort,
                inside: Counter[str] = Counter(sorts[:position]),
            ) -> Computation:
                """Replace the innermost parameter by its weakened value.

                Parameters
                ----------
                term : Value
                    The term so far.
                value : Value
                    The parameter's value.
                value_type : TypeExpr
                    The value's type.
                value_sort : str
                    The value's sort.
                inside : Counter[str]
                    The number of parameters of each sort still inside the
                    value's context.

                Returns
                -------
                Computation
                    The substitution.
                """
                return self.bind(
                    "weakened",
                    value_type,
                    self.shifted(
                        value,
                        value_type,
                        [
                            (variable, _int(0), _int(amount))
                            for variable, amount in inside.items()
                        ],
                    ),
                    lambda weakened: self.operation(
                        operations.op(sort, "instantiate", value_sort),
                        term,
                        Var(local=weakened),
                    ),
                )

            steps.append(substituted)

        def run(position: int, term: Value) -> Computation:
            """Run the steps from one position on.

            Parameters
            ----------
            position : int
                The next step.
            term : Value
                The term so far.

            Returns
            -------
            Computation
                The remaining steps.
            """
            if position == len(steps):
                return Return(value=term)
            return self.bind(
                "instantiating",
                body.type,
                steps[position](term),
                lambda next_: run(position + 1, Var(local=next_)),
            )

        return run(0, Var(local=body))

    def computed(
        self,
        pattern: Pattern,
        bindings: dict[str, Local],
        then: Callable[[dict[str, Local]], Computation],
    ) -> Computation:
        """Bind the value of every instantiation in a pattern, then continue.

        Parameters
        ----------
        pattern : Pattern
            A pattern whose variables the bindings fix.
        bindings : dict[str, Local]
            The bindings.
        then : Callable[[dict[str, Local]], Computation]
            What to run with the instantiations bound.

        Returns
        -------
        Computation
            The computations, innermost the continuation.
        """
        pending: list[_Inst] = []

        def collect(node: Pattern) -> None:
            """Collect the instantiations of a pattern, innermost first.

            Parameters
            ----------
            node : Pattern
                The pattern.
            """
            if isinstance(node, _Inst):
                for value in node.values:
                    collect(value)
                if node.key not in {item.key for item in pending}:
                    pending.append(node)
            elif isinstance(node, _App):
                for argument in node.args:
                    collect(argument)

        collect(pattern)

        def step(position: int, current: dict[str, Local]) -> Computation:
            """Bind the instantiations from one position on.

            Parameters
            ----------
            position : int
                The next instantiation.
            current : dict[str, Local]
                The bindings so far.

            Returns
            -------
            Computation
                The remaining bindings, innermost the continuation.
            """
            if position == len(pending):
                return then(current)
            node = pending[position]
            if node.key in current:
                return step(position + 1, current)
            body = current[node.variable]
            return self.bind(
                "instantiated",
                body.type,
                self.instantiation(node, body, current),
                lambda local: step(position + 1, {**current, node.key: local}),
            )

        return step(0, bindings)

    def match_instantiation(
        self,
        value: Local,
        pattern: _Inst,
        bindings: dict[str, Local],
        result: TypeExpr,
        continue_with: _Continuation,
        failure: Callable[[], Computation],
        *path: str | int,
    ) -> Computation:
        """Match a value against an instantiation.

        An instantiation of the variable at distinct variable terms is an
        abstraction: the body is the value with every free occurrence of
        those variables made its parameters, as for a higher-order pattern
        in the sense of
        [Miller (1991)](https://doi.org/10.1093/logcom/1.4.497), and the
        value matches only when no other variable bound around it occurs,
        so the body is the unique solution with no free occurrence of the
        abstracted variables. A first occurrence binds the variable to the
        body, and a later one compares them. A variable may be bound
        around the occurrence or free in the item, its index a number an
        earlier premise fixes. Otherwise every input is bound by an earlier
        premise, as the presentation's validation requires, and the value
        is compared with the computed instantiation.

        Parameters
        ----------
        value : Local
            The value matched.
        pattern : _Inst
            The instantiation.
        bindings : dict[str, Local]
            The variables bound so far.
        result : TypeExpr
            The type the continuation produces.
        continue_with : _Continuation
            What to run once the pattern matches.
        failure : Callable[[], Computation]
            What to run when it does not.
        *path : str | int
            The match's path.

        Returns
        -------
        Computation
            The match.
        """
        del path
        indices = _abstraction_indices(pattern)
        if indices is not None:
            unbound = [
                name
                for index in indices
                for name in _pattern_variables(index)
                if name not in bindings
            ]
            if unbound:
                raise TypeError(
                    f"the abstraction {pattern.key} reads {unbound[0]!r} before a "
                    "premise binds it, which the presentation's validation excludes"
                )
            bound = bindings.get(pattern.variable)
            if bound is None:
                return self.abstracted(
                    value,
                    pattern,
                    tuple(self.instantiate(index, bindings) for index in indices),
                    failure,
                    lambda body: continue_with({**bindings, pattern.variable: body}),
                )
            return self.abstracted(
                value,
                pattern,
                tuple(self.instantiate(index, bindings) for index in indices),
                failure,
                lambda body: self.bind(
                    "same",
                    BOOL,
                    self.same_term(Var(local=bound), Var(local=body), bound.type),
                    lambda same: If(
                        condition=Var(local=same),
                        then=continue_with(bindings),
                        otherwise=failure(),
                    ),
                ),
            )
        return self.computed(
            pattern,
            bindings,
            lambda current: self.bind(
                "same",
                BOOL,
                self.same_term(
                    Var(local=current[pattern.key]), Var(local=value), value.type
                ),
                lambda same: If(
                    condition=Var(local=same),
                    then=continue_with(bindings),
                    otherwise=failure(),
                ),
            ),
        )

    def abstracted(
        self,
        value: Local,
        pattern: _Inst,
        indices: tuple[Value, ...],
        failure: Callable[[], Computation],
        then: Callable[[Local], Computation],
    ) -> Computation:
        """Abstract a value over the variables an abstraction names.

        The value is lifted past the body's parameters; each named
        variable is replaced by its parameter, keeping every other index;
        each variable bound around the occurrence must then be absent,
        and the indices above them are lowered past them. Each variable
        sort is counted on its own. A negative index or two equal indices
        of one sort name no unique body, and fail the match.

        Parameters
        ----------
        value : Local
            The value, in the context of the item and the variables bound
            around the occurrence.
        pattern : _Inst
            The instantiation.
        indices : tuple of Value
            The index of each value's variable at the occurrence,
            outermost first.
        failure : Callable[[], Computation]
            What to run when the indices name no unique body or a variable
            bound around the occurrence that is no parameter occurs.
        then : Callable[[Local], Computation]
            What to run with the body.

        Returns
        -------
        Computation
            The abstraction.
        """
        operations, sort = self.syntax_sort(value.type)
        sorts = [self.parameter_sort(label)[1] for label in pattern.parameters]
        spaces = self.spaces(operations)
        around = [
            (variable, sorts.count(variable) + index)
            for variable, space in spaces.items()
            for index in range(pattern.depth[space])
        ]

        def strengthen(bound: int, term: Local) -> Computation:
            """Check the variables bound around the occurrence are gone, then lower.

            Parameters
            ----------
            bound : int
                The next variable bound around the occurrence.
            term : Local
                The term so far.

            Returns
            -------
            Computation
                The remaining checks, innermost the continuation.
            """
            if bound == len(around):
                if not around:
                    return then(term)
                return self.bind(
                    "strengthened",
                    value.type,
                    self.shifted(
                        Var(local=term),
                        value.type,
                        [
                            (
                                variable,
                                _int(sorts.count(variable) + pattern.depth[space]),
                                _int(-pattern.depth[space]),
                            )
                            for variable, space in spaces.items()
                            if pattern.depth[space]
                        ],
                    ),
                    then,
                )
            variable, index = around[bound]
            return self.bind(
                "occurs",
                BOOL,
                self.operation(
                    operations.op(sort, "occurs", variable),
                    Var(local=term),
                    _int(index),
                ),
                lambda occurs: If(
                    condition=Var(local=occurs),
                    then=failure(),
                    otherwise=strengthen(bound + 1, term),
                ),
            )

        def replace(position: int, term: Local) -> Computation:
            """Replace the named variables from one on by their parameters.

            Parameters
            ----------
            position : int
                The next parameter, counted from the outermost.
            term : Local
                The term so far.

            Returns
            -------
            Computation
                The remaining replacements, innermost the continuation.
            """
            if position == len(indices):
                return strengthen(0, term)
            variable = sorts[position]
            index = self.primitive(
                "add_int", indices[position], _int(sorts.count(variable))
            )
            parameter = self.constructor(
                pattern.parameters[position],
                (_int(sorts[position + 1 :].count(variable)),),
            )
            return self.bind(
                "abstracting",
                value.type,
                self.operation(
                    operations.op(sort, "subst", variable),
                    Var(local=term),
                    index,
                    parameter,
                ),
                lambda substituted: self.bind(
                    "abstracted",
                    value.type,
                    self.operation(
                        operations.op(sort, "shift", variable),
                        Var(local=substituted),
                        index,
                        _int(1),
                    ),
                    lambda next_: replace(position + 1, next_),
                ),
            )

        def guarded(position: int) -> Computation:
            """Check the indices from one on are natural and distinct, then abstract.

            Parameters
            ----------
            position : int
                The next index.

            Returns
            -------
            Computation
                The remaining checks, innermost the abstraction.
            """
            if position == len(indices):
                if not indices:
                    return strengthen(0, value)
                return self.bind(
                    "lifted",
                    value.type,
                    self.shifted(
                        Var(local=value),
                        value.type,
                        [
                            (variable, _int(0), _int(count))
                            for variable, count in Counter(sorts).items()
                        ],
                    ),
                    lambda lifted: replace(0, lifted),
                )
            checks = [
                self.primitive("lt_int", indices[position], _int(0)),
                *(
                    self.primitive("eq_int", indices[earlier], indices[position])
                    for earlier in range(position)
                    if sorts[earlier] == sorts[position]
                ),
            ]
            rest = guarded(position + 1)
            for condition in reversed(checks):
                rest = If(condition=condition, then=failure(), otherwise=rest)
            return rest

        return guarded(0)

    def term_path(self, purpose: str, type_: TypeExpr) -> tuple[str | int, ...]:
        """The path of a case analysis over one term type for one purpose.

        Parameters
        ----------
        purpose : str
            The computation the case belongs to, ``"show"`` say.
        type_ : TypeExpr
            The item type or a data type.

        Returns
        -------
        tuple of str or int
            The purpose alone for the item type, and with the data type's
            index otherwise, so cases over one family at two types have
            distinct scopes.
        """
        data = self.system.data_of(type_)
        return (purpose,) if data is None else (purpose, "data", data.index)

    def same_term(self, left: Value, right: Value, type_: TypeExpr) -> Computation:
        """Whether two items, integers, strings, or data values of one type are equal.

        Items compare by the deduction's equality, integers and strings by
        value, and data values by their type's structural equality.

        Parameters
        ----------
        left, right : Value
            The values.
        type_ : TypeExpr
            Their type: the item type, ``Int``, ``String``, or a data type.

        Returns
        -------
        Computation
            The comparison.
        """
        if type_ == INT:
            return Return(value=self.primitive("eq_int", left, right))
        if type_ == STRING:
            return Return(value=self.primitive("eq_string", left, right))
        return self.call(self.system.term_names(type_, "eq"), (left, right))

    # -- derivation -----------------------------------------------------

    def derivation(self, signature: ComputationSignature) -> NamedComputation:
        """Derive an item by one rule application or one axiom.

        A span-shaped system derives the items over a span: an axiom
        over a one-token span, or a rule with several premises whose
        spans split the conclusion's at chosen positions, each premise
        derived over its own smaller span; the unary rules then extend
        the item by the closure. The recursion thus follows the
        sentence, and only the closure, over one span, needs its own
        bound. Nonlexical systems use the weighted chart computations instead.

        Rules are grouped by the shape of their premises: the spans the
        premises cover relative to the conclusion's, or, without spans,
        their number. A derivation derives the group's premises once,
        then chooses a rule of the group and matches the premises
        against its patterns, so the sub-derivations are shared by every
        rule of the same shape.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.

        Returns
        -------
        NamedComputation
            The computation, which answers the conclusion of the chosen
            rule having added its weight.
        """
        if self.system.schema_categories_cell[0]:
            return self.schema_derivation(signature)
        if self.system.by_yield:
            return self.yield_derivation(signature)
        system = self.system
        item = system.item
        repeats: Local | None = None
        start = Local(name="start", type=INT)
        stop = Local(name="stop", type=INT)
        assert system.span_shaped_cell[0]
        repeats = Local(name="repeats", type=INT) if system.chained else None
        tokens = Local(name="tokens", type=self.inputs(signature)[-1])
        parameters: tuple[Local, ...] = (
            *((repeats,) if repeats is not None else ()),
            start,
            stop,
            tokens,
        )

        def recursion(low: Value, high: Value) -> Call:
            """Derive an item over a sub-span.

            Parameters
            ----------
            low : Value
                The sub-span's start.
            high : Value
                Its end.

            Returns
            -------
            Call
                The recursive call.
            """
            prefix = (Var(local=repeats),) if repeats is not None else ()
            return self.call(signature.name, (*prefix, low, high, Var(local=tokens)))

        axiom_alternative: Computation = If(
            condition=self.primitive(
                "eq_int",
                Var(local=stop),
                self.primitive("add_int", Var(local=start), _int(1)),
            ),
            then=self.call(system.name("axiom"), (Var(local=start), Var(local=tokens))),
            otherwise=self.fail(item, "derive", "lexical", "span"),
        )
        groups = [group for group in self.rule_groups() if group.arity > 1]
        alternatives = TensorValue(
            items=tuple(_int(index) for index in range(-1, len(groups))),
            result_type=tensor_type(
                INT, (IndexLiteral(value=len(groups) + 1, sort=NAT),)
            ),
        )

        def group_body(group_index: int, group: _Group) -> Computation:
            """Apply one rule of a group.

            Parameters
            ----------
            group_index : int
                The group's index.
            group : _Group
                The group.

            Returns
            -------
            Computation
                The application.
            """
            path: tuple[str | int, ...] = ("derive", "group", group_index)

            def choose_positions(
                remaining: list[str], chosen: dict[str, Local]
            ) -> Computation:
                """Choose a value for each split the group's premises need.

                Parameters
                ----------
                remaining : list[str]
                    The normalized position names still to choose.
                chosen : dict[str, Local]
                    The positions chosen so far, by normalized name.

                Returns
                -------
                Computation
                    The choices, innermost the premises.
                """
                if not remaining:
                    return premises(0, chosen, [])
                name = remaining[0]
                return self.bind(
                    "split",
                    INT,
                    self.choose_position(*path, "position", name),
                    lambda split: If(
                        condition=self.primitive(
                            "and",
                            self.primitive(
                                "lt_int", Var(local=start), Var(local=split)
                            ),
                            self.primitive("lt_int", Var(local=split), Var(local=stop)),
                        ),
                        then=choose_positions(remaining[1:], {**chosen, name: split}),
                        otherwise=self.fail(item, *path, "position", name),
                    ),
                )

            def positions(index: int, chosen: dict[str, Local]) -> dict[str, Local]:
                """The bindings a rule's position variables start from.

                Parameters
                ----------
                index : int
                    The rule's index.
                chosen : dict[str, Local]
                    The positions, by normalized name.

                Returns
                -------
                dict[str, Local]
                    Each position variable bound to its position.
                """
                return {
                    name: chosen[normalized]
                    for name, normalized in group.names[index].items()
                }

            def premises(
                position: int, chosen: dict[str, Local], derived: list[Local]
            ) -> Computation:
                """Derive the group's premises from a position on.

                Parameters
                ----------
                position : int
                    The next premise.
                chosen : dict[str, Local]
                    The positions, by normalized name.
                derived : list[Local]
                    The premises derived so far.

                Returns
                -------
                Computation
                    The derivations, innermost the rule choice.
                """
                if position == group.arity:
                    return self.apply_group(
                        group,
                        derived,
                        lambda index: positions(index, chosen),
                        lambda value: Return(value=value),
                        *path,
                    )
                low, high = group.spans[position]
                call = recursion(Var(local=chosen[low]), Var(local=chosen[high]))
                return self.bind(
                    "premise",
                    item,
                    call,
                    lambda value: premises(position + 1, chosen, [*derived, value]),
                )

            return choose_positions(list(group.splits), {"L": start, "R": stop})

        base = self.bind(
            "alternative",
            INT,
            self.choose(
                alternatives,
                INT,
                IndexLiteral(value=len(groups) + 1, sort=NAT),
                "derive",
                "choose",
            ),
            lambda chosen: If(
                condition=self.primitive("eq_int", Var(local=chosen), _int(-1)),
                then=axiom_alternative,
                otherwise=self._choice_dispatch(
                    chosen,
                    len(groups),
                    lambda index: group_body(index, groups[index]),
                    lambda: self.fail(item, "derive", "none"),
                ),
            ),
        )
        body: Computation = If(
            condition=self.primitive("lt_int", Var(local=start), Var(local=stop)),
            then=self.bind(
                "base", item, base, lambda found: self.closed(repeats, found)
            ),
            otherwise=self.fail(item, "derive", "span"),
        )
        return self.computation(signature, parameters, body)

    def schema_derivation(self, signature: ComputationSignature) -> NamedComputation:
        """Derive one expected category of a schema chart.

        The ordinary deduction computation enumerates an arbitrary item
        before matching it against a rule. A schema chart has a finite
        category algebra, so it can run goal-directed instead: every
        recursive call carries the ground category its parent rule needs.
        This is the recursive counterpart of the classic chart's sparse
        rule tensors and avoids enumerating every category tuple only to
        reject nearly all of them.

        Parameters
        ----------
        signature : ComputationSignature
            The goal-directed derivation signature.

        Returns
        -------
        NamedComputation
            The checked derivation computation.
        """
        system = self.system
        item = system.item
        fuel = Local(name="fuel", type=INT)
        start = Local(name="start", type=INT)
        stop = Local(name="stop", type=INT)
        expected = Local(name="expected", type=item)
        tokens = Local(name="tokens", type=signature.parameters[4])
        parameters = (fuel, start, stop, expected, tokens)
        spent = self.primitive("sub_int", Var(local=fuel), _int(1))

        def recursion(low: Value, high: Value, category: Pattern) -> Call:
            """Call the derivation on a ground premise category."""
            return self.call(
                signature.name,
                (spent, low, high, self.ground(category), Var(local=tokens)),
            )

        def answer() -> Return:
            """Return the expected category over the current span."""
            return Return(
                value=self.constructor(
                    SPAN,
                    (Var(local=start), Var(local=stop), Var(local=expected)),
                )
            )

        def weighted(index: int, rule: _Rule) -> Computation:
            """Add one concrete rule's learned log weight."""

            def added(weight: Value) -> Computation:
                """Add the carrier weight and return the chart item."""
                return Bind(
                    binder=system.local("added", UNIT),
                    first=self.add_weight(weight, "derive", "rule", index, "weight"),
                    then=answer(),
                )

            if not rule.learnable:
                return added(self.weight_of(None))
            return self.bind(
                "raw",
                REAL,
                self.parameter(
                    self.parameter_name(rule.weight_member),
                    "derive",
                    "rule",
                    index,
                    "parameter",
                ),
                lambda raw: added(self.weight_of(Var(local=raw))),
            )

        def apply_rule(index: int) -> Computation:
            """Apply one ground unary or binary schema rule."""
            rule = system.rules[index]

            def premises() -> Computation:
                """Derive the selected rule's ground premises."""
                if len(rule.premises) == 1:
                    premise = rule.premises[0]
                    assert isinstance(premise, _App) and premise.symbol == SPAN
                    return self.bind(
                        "premise",
                        item,
                        recursion(Var(local=start), Var(local=stop), premise.args[2]),
                        lambda _: weighted(index, rule),
                    )
                left, right = rule.premises
                assert isinstance(left, _App) and left.symbol == SPAN
                assert isinstance(right, _App) and right.symbol == SPAN
                split_index = system.local("k", INT)
                return self.bind(
                    "split",
                    INT,
                    self.choose(
                        Comprehension(
                            binder=split_index,
                            extent=self.extent,
                            body=Var(local=split_index),
                            result_type=tensor_type(INT, (self.extent,)),
                        ),
                        INT,
                        self.extent,
                        "derive",
                        "rule",
                        index,
                        "split",
                    ),
                    lambda split: If(
                        condition=self.primitive(
                            "and",
                            self.primitive(
                                "lt_int", Var(local=start), Var(local=split)
                            ),
                            self.primitive("lt_int", Var(local=split), Var(local=stop)),
                        ),
                        then=self.bind(
                            "left",
                            item,
                            recursion(Var(local=start), Var(local=split), left.args[2]),
                            lambda _: self.bind(
                                "right",
                                item,
                                recursion(
                                    Var(local=split), Var(local=stop), right.args[2]
                                ),
                                lambda _: weighted(index, rule),
                            ),
                        ),
                        otherwise=self.fail(item, "derive", "rule", index, "split"),
                    ),
                )

            return premises()

        lexical = If(
            condition=self.primitive(
                "eq_int",
                Var(local=stop),
                self.primitive("add_int", Var(local=start), _int(1)),
            ),
            then=self.call(
                system.name("axiom"),
                (Var(local=start), Var(local=expected), Var(local=tokens)),
            ),
            otherwise=self.fail(item, "derive", "lexical", "span"),
        )
        rules_by_category: list[list[int]] = [
            [] for _ in system.schema_categories_cell[0]
        ]
        for rule_index, rule in enumerate(system.rules):
            conclusion = rule.conclusion
            assert isinstance(conclusion, _App) and conclusion.symbol == SPAN
            category = conclusion.args[2]
            category_index = system.schema_categories_cell[0].index(category)
            rules_by_category[category_index].append(rule_index)

        def category_dispatch(category_index: int) -> Computation:
            """Choose only rules whose result is the expected category."""
            if category_index == len(system.schema_categories_cell[0]):
                return self.fail(item, "derive", "category")
            rule_indices = rules_by_category[category_index]
            alternatives = TensorValue(
                items=(_int(-1), *(_int(index) for index in rule_indices)),
                result_type=tensor_type(
                    INT, (IndexLiteral(value=len(rule_indices) + 1, sort=NAT),)
                ),
            )

            def rule_dispatch(chosen: Local, offset: int) -> Computation:
                """Dispatch one rule from the category-specific choice."""
                if offset == len(rule_indices):
                    return self.fail(item, "derive", "none")
                rule_index = rule_indices[offset]
                return If(
                    condition=self.primitive(
                        "eq_int", Var(local=chosen), _int(rule_index)
                    ),
                    then=apply_rule(rule_index),
                    otherwise=rule_dispatch(chosen, offset + 1),
                )

            category = system.schema_categories_cell[0][category_index]
            return self.bind(
                "same",
                BOOL,
                self.call(
                    system.name("eq"),
                    (Var(local=expected), self.ground(category)),
                ),
                lambda same: If(
                    condition=Var(local=same),
                    then=self.bind(
                        "alternative",
                        INT,
                        self.choose(
                            alternatives,
                            INT,
                            IndexLiteral(value=len(rule_indices) + 1, sort=NAT),
                            "derive",
                            "choose",
                            category_index,
                        ),
                        lambda chosen: If(
                            condition=self.primitive(
                                "eq_int", Var(local=chosen), _int(-1)
                            ),
                            then=lexical,
                            otherwise=rule_dispatch(chosen, 0),
                        ),
                    ),
                    otherwise=category_dispatch(category_index + 1),
                ),
            )

        body = If(
            condition=self.primitive("le_int", Var(local=fuel), _int(0)),
            then=self.fail(item, "derive", "fuel"),
            otherwise=category_dispatch(0),
        )
        return self.computation(signature, parameters, body)

    def conclude(
        self,
        index: int,
        rule: _Rule,
        bindings: dict[str, Local],
        then: Callable[[Value], Computation],
    ) -> Computation:
        """Instantiate a rule's conclusion, add its weight, and continue.

        Parameters
        ----------
        index : int
            The rule's index.
        rule : _Rule
            The rule.
        bindings : dict[str, Local]
            The complete bindings.
        then : Callable[[Value], Computation]
            What to run with the conclusion once its weight is added.

        Returns
        -------
        Computation
            The weighted conclusion.
        """
        return self.viewed(
            rule,
            bindings,
            self.system.item,
            lambda: self.fail(self.system.item, "derive", "rule", index, "view"),
            lambda matched: self.computed(
                rule.conclusion,
                matched,
                lambda computed: self.concluded(index, rule, computed, then),
            ),
            "derive",
            "rule",
            index,
        )

    def concluded(
        self,
        index: int,
        rule: _Rule,
        bindings: dict[str, Local],
        then: Callable[[Value], Computation],
    ) -> Computation:
        """Build a rule's conclusion once its instantiations are bound.

        Parameters
        ----------
        index : int
            The rule's index.
        rule : _Rule
            The rule.
        bindings : dict[str, Local]
            The bindings, with every instantiation of the conclusion.
        then : Callable[[Value], Computation]
            What to run with the conclusion once its weight is added.

        Returns
        -------
        Computation
            The weighted conclusion.
        """
        system = self.system
        conclusion = self.instantiate(rule.conclusion, bindings)
        if system.depth_cell[0] is not None:
            # The declared depth bounds the conclusion's category, as the
            # agenda engine's side condition does; a deeper conclusion is
            # not derived.
            bound = system.depth_cell[0]
            return self.bind(
                "measured",
                INT,
                self.call(system.name("depth"), (conclusion,)),
                lambda measured: If(
                    condition=self.primitive(
                        "le_int", Var(local=measured), _int(bound)
                    ),
                    then=self.weighted_conclusion(
                        index, rule, bindings, conclusion, then
                    ),
                    otherwise=self.fail(system.item, "derive", "rule", index, "depth"),
                ),
            )
        return self.weighted_conclusion(index, rule, bindings, conclusion, then)

    def viewed(
        self,
        rule: _Rule,
        bindings: dict[str, Local],
        result: TypeExpr,
        rejected: Callable[[], Computation],
        then: _Continuation,
        *path: str | int,
    ) -> Computation:
        """Match a rule's views on what its premises bind, then continue.

        Each view's computation runs on the value it reads, and its image
        is matched against the view's pattern, which binds the rest of the
        pattern's variables.

        Parameters
        ----------
        rule : _Rule
            The rule.
        bindings : dict[str, Local]
            What the premises bind.
        result : TypeExpr
            The type the continuation produces.
        rejected : Callable[[], Computation]
            What runs when an image does not match its pattern.
        then : _Continuation
            What runs with the extended bindings.
        *path : str | int
            The path of the matches.

        Returns
        -------
        Computation
            The views in order, innermost the continuation.
        """
        presentation = self.system.presentation_cell[0]
        assert presentation is not None

        def step(position: int, current: dict[str, Local]) -> Computation:
            """Match the views from one position on.

            Parameters
            ----------
            position : int
                The next view.
            current : dict[str, Local]
                The bindings so far.

            Returns
            -------
            Computation
                The remaining matches.
            """
            if position == len(rule.views):
                return then(current)
            view = rule.presented.rule.views[position]
            computation = presentation.presentation.view_computation(view)
            return self.bind(
                "image",
                computation.type.result,
                Call(
                    callee=computation.id,
                    name=computation.name,
                    static_arguments=(),
                    arguments=tuple(
                        Var(local=current[name]) for name in view.arguments
                    ),
                    result_type=computation.type.result,
                    effects=EMPTY_ROW,
                    origin=self.elaborator._origin(
                        rule.presented.source,
                        (*self.path, "rules", rule.presented.index, "view", position),
                        "deduction-rule-view",
                    ),
                ),
                lambda image: self.natural_image(
                    view.pattern,
                    image,
                    lambda: self.match(
                        image,
                        rule.views[position],
                        current,
                        result,
                        lambda extended: step(position + 1, extended),
                        *path,
                        "view",
                        position,
                        failed=rejected,
                    ),
                    rejected,
                ),
            )

        return step(0, bindings)

    def natural_image(
        self,
        pattern: IndexTerm,
        image: Local,
        admitted: Callable[[], Computation],
        rejected: Callable[[], Computation],
    ) -> Computation:
        """Continue with a view's image where its pattern admits it.

        Only a variable of the natural-number sort refuses an image of its
        type: a negative integer (`quivers.qiec.rules.admits_image`).

        Parameters
        ----------
        pattern : IndexTerm
            The view's pattern.
        image : Local
            The image.
        admitted : Callable[[], Computation]
            What runs with an admitted image.
        rejected : Callable[[], Computation]
            What runs otherwise.

        Returns
        -------
        Computation
            The test, or the continuation alone when no image is refused.
        """
        if not (isinstance(pattern, IndexVariable) and pattern.sort == NAT):
            return admitted()
        return self.bind(
            "natural",
            BOOL,
            Return(value=self.primitive("le_int", _int(0), Var(local=image))),
            lambda natural: If(
                condition=Var(local=natural), then=admitted(), otherwise=rejected()
            ),
        )

    def guard_application(
        self,
        rule: _Rule,
        bindings: dict[str, Local],
        admitted: Computation,
        rejected: Callable[[], Computation],
    ) -> Computation:
        """Decide the rule's scopes and guard on the complete matching bindings.

        A scope ``T : S[N]`` holds when every free variable of ``T`` of the
        scope's sort lies below ``N``, that is when shifting those
        variables from ``N`` up leaves ``T`` unchanged.

        Parameters
        ----------
        rule : _Rule
            The rule.
        bindings : dict[str, Local]
            The complete bindings.
        admitted : Computation
            What runs when every scope and the guard hold.
        rejected : Callable[[], Computation]
            What runs otherwise.

        Returns
        -------
        Computation
            The decision.
        """
        for scope in reversed(rule.presented.rule.scopes):
            admitted = self.scope_check(
                rule.presented.rule, scope, bindings, admitted, rejected
            )
        condition = rule.presented.rule.side_condition
        if condition is None:
            return admitted
        presentation = self.system.presentation_cell[0]
        assert presentation is not None
        guard = presentation.presentation.conditions_by_id[condition.computation]
        return self.bind(
            "rule_guard",
            BOOL,
            Call(
                callee=guard.id,
                name=guard.name,
                static_arguments=(),
                arguments=tuple(
                    Var(local=bindings[name]) for name in condition.arguments
                ),
                result_type=BOOL,
                effects=EMPTY_ROW,
                origin=self.elaborator._origin(
                    rule.presented.source,
                    (*self.path, "rules", rule.presented.index, "guard"),
                    "deduction-rule-guard",
                ),
            ),
            lambda decision: If(
                condition=Var(local=decision), then=admitted, otherwise=rejected()
            ),
        )

    def scope_check(
        self,
        rule: Rule,
        scope: RuleScope,
        bindings: dict[str, Local],
        admitted: Computation,
        rejected: Callable[[], Computation],
    ) -> Computation:
        """Require a term's free variables of one sort to lie below a bound.

        A variable the rule writes as the body of a scope with ``k``
        variables of the sort is scoped as the abstraction, so its body's
        free variables lie below the bound plus ``k`` (`scope_width`).

        Parameters
        ----------
        rule : Rule
            The presented rule.
        scope : RuleScope
            The scope.
        bindings : dict[str, Local]
            The complete bindings, the scoped variable's and the bound's
            among them.
        admitted : Computation
            What runs when the scope holds.
        rejected : Callable[[], Computation]
            What runs otherwise.

        Returns
        -------
        Computation
            The check.
        """
        term = bindings[scope.variable]
        operations, sort = self.syntax_sort(term.type)
        width = scope_width(rule, scope)
        variable = next(
            name
            for name, space in self.spaces(operations).items()
            if space == scope.space
        )
        bound: Value = Var(local=bindings[scope.bound])
        if width:
            bound = self.primitive("add_int", bound, _int(width))
        # Shifting at the upper bound leaves a negative index untouched.
        # Check both endpoints directly, including inside a vacuous rule.
        return self.bind(
            "outside",
            BOOL,
            self.operation(
                operations.outside_scope(sort, variable), Var(local=term), bound
            ),
            lambda outside: If(
                condition=Var(local=outside), then=rejected(), otherwise=admitted
            ),
        )

    def weighted_conclusion(
        self,
        index: int,
        rule: _Rule,
        bindings: dict[str, Local],
        conclusion: Value,
        then: Callable[[Value], Computation],
    ) -> Computation:
        """Add a rule's weight, then continue with its conclusion.

        Parameters
        ----------
        index : int
            The rule's index.
        rule : _Rule
            The rule.
        bindings : dict[str, Local]
            The complete bindings.
        conclusion : Value
            The instantiated conclusion.
        then : Callable[[Value], Computation]
            What to run with the conclusion once its weight is added.

        Returns
        -------
        Computation
            The weighted conclusion.
        """
        system = self.system

        def weighted(weight: Value) -> Computation:
            """Add the weight, then continue.

            Parameters
            ----------
            weight : Value
                The weight.

            Returns
            -------
            Computation
                The sequence.
            """
            return Bind(
                binder=system.local("added", UNIT),
                first=self.add_weight(weight, "derive", "rule", index, "weight"),
                then=then(conclusion),
            )

        return self.guard_application(
            rule,
            bindings,
            self.application_weight(index, rule, bindings, weighted),
            lambda: self.fail(system.item, "derive", "rule", index, "guard"),
        )

    def application_weight(
        self,
        index: int,
        rule: _Rule,
        bindings: dict[str, Local],
        then: Callable[[Value], Computation],
    ) -> Computation:
        """Select a weight after the rule's premise telescope has matched."""
        operation = self.computed_weights.get(index)
        if operation is not None:
            source = rule.presented
            return self.bind(
                "computed_weight",
                LOG_WEIGHT,
                Call(
                    callee=operation.id,
                    name=operation.name,
                    static_arguments=(),
                    arguments=tuple(
                        Var(local=bindings[binder.name])
                        for binder in source.rule.written
                        if isinstance(binder, IndexBinder)
                    ),
                    result_type=LOG_WEIGHT,
                    effects=EMPTY_ROW,
                    origin=self.elaborator._origin(
                        source.source, (*self.path, "rules", index, "weight"), "call"
                    ),
                ),
                lambda weight: then(
                    self.primitive("require_rule_log_weight", Var(local=weight))
                ),
            )
        if self.system.normalized_cell[0]:
            return self.production_weight(("rule", rule.presented.index), then)
        if self.system.semiring.log_weights and rule.reads_weight:
            return self.rule_weight(rule, index, bindings, then)
        return then(self.weight_of(None))

    def depth_measure(
        self, signature: ComputationSignature, of: TypeExpr | None = None
    ) -> NamedComputation:
        """The constructor-tree depth of an item's category, or of a data value.

        Atoms, bound variables, and positions have depth zero; a ``span``
        has its category's depth; any other constructor, a data
        constructor included, adds one to the deepest of its fields that
        are not integers. This is the agenda engine's measure, which its
        ``depth`` side condition compares against the bound.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.
        of : TypeExpr or None
            The data type measured, or the item type when omitted.

        Returns
        -------
        NamedComputation
            The computation.
        """
        system = self.system
        measured = of or system.item
        item = Local(name="item", type=measured)

        def branch(symbol: str) -> Callable[[tuple[Local, ...]], Computation]:
            """The depth of one constructor applied to its fields.

            Parameters
            ----------
            symbol : str
                The constructor's symbol.

            Returns
            -------
            Callable[[tuple[Local, ...]], Computation]
                The branch body builder.
            """

            def body(fields: tuple[Local, ...]) -> Computation:
                """Measure the constructor's fields.

                Parameters
                ----------
                fields : tuple[Local, ...]
                    The fields.

                Returns
                -------
                Computation
                    The depth.
                """
                if symbol == SPAN and of is None and _reads_chart_spans(system):
                    return self.call(signature.name, (Var(local=fields[2]),))
                if symbol == BOUND and of is None:
                    return Return(value=_int(0))
                nested = [field for field in fields if field.type not in (INT, STRING)]
                if not fields:
                    return Return(value=_int(0))

                def deepest(position: int, most: Value) -> Computation:
                    """Fold the item fields' depths into their maximum.

                    Parameters
                    ----------
                    position : int
                        The next item field.
                    most : Value
                        The deepest so far.

                    Returns
                    -------
                    Computation
                        One more than the maximum.
                    """
                    if position == len(nested):
                        return Return(value=self.primitive("add_int", most, _int(1)))
                    field = nested[position]
                    return self.bind(
                        "inner",
                        INT,
                        self.call(
                            system.term_names(field.type, "depth"),
                            (Var(local=field),),
                        ),
                        lambda inner: deepest(
                            position + 1,
                            self.primitive("max_int", most, Var(local=inner)),
                        ),
                    )

                return deepest(0, _int(0))

            return body

        body = self.case(
            Var(local=item),
            INT,
            {symbol: branch(symbol) for symbol in system.term_constructors(measured)},
            lambda: Return(value=_int(0)),
            *self.term_path("depth", measured),
            of=measured,
        )
        return self.computation(signature, (item,), body)

    def _choice_dispatch(
        self,
        chosen: Local,
        size: int,
        branch: Callable[[int], Computation],
        missing: Callable[[], Computation],
    ) -> Computation:
        """Select a generated branch without a linear-depth checked term.

        A large finite choice first checks the position's range. Each split
        then preserves a half-open interval of possible positions, so a
        singleton interval has exactly one matching branch. Branches are
        built in ordinal order and only the selected body executes.
        """
        selected = Var(local=chosen)

        def chain(index: int) -> Computation:
            if index == size:
                return missing()
            return If(
                condition=self.primitive("eq_int", selected, _int(index)),
                then=branch(index),
                otherwise=chain(index + 1),
            )

        if size <= 8:
            return chain(0)

        def split(start: int, stop: int) -> Computation:
            if stop - start == 1:
                return branch(start)
            middle = (start + stop) // 2
            return If(
                condition=self.primitive("lt_int", selected, _int(middle)),
                then=split(start, middle),
                otherwise=split(middle, stop),
            )

        return If(
            condition=self.primitive(
                "and",
                self.primitive("le_int", _int(0), selected),
                self.primitive("lt_int", selected, _int(size)),
            ),
            then=split(0, size),
            otherwise=missing(),
        )

    def apply_group(
        self,
        group: _Group,
        derived: list[Local],
        positions: Callable[[int], dict[str, Local]],
        then: Callable[[Value], Computation],
        *path: str | int,
    ) -> Computation:
        """Choose a rule of a group and match its premises against derived items.

        Parameters
        ----------
        group : _Group
            The group, whose premises share one shape.
        derived : list[Local]
            The derived premise items, in premise order.
        positions : Callable[[int], dict[str, Local]]
            For a rule index, the bindings its position variables start
            from.
        then : Callable[[Value], Computation]
            What to run with the chosen rule's weighted conclusion.
        *path : str | int
            The group's path.

        Returns
        -------
        Computation
            The rule choice, each rule's matches innermost.
        """
        item = self.system.item

        def match_rule(entry: tuple[int, _Rule]) -> Computation:
            """Match the derived premises against one rule's patterns.

            Parameters
            ----------
            entry : tuple[int, _Rule]
                The rule and its index.

            Returns
            -------
            Computation
                The matches, innermost the conclusion.
            """
            index, rule = entry

            def step(position: int, current: dict[str, Local]) -> Computation:
                """Match the premises from a position on.

                Parameters
                ----------
                position : int
                    The next premise.
                current : dict[str, Local]
                    The bindings so far.

                Returns
                -------
                Computation
                    The match from that premise on.
                """
                if position == len(rule.premises):
                    return self.conclude(index, rule, current, then)
                return self.match(
                    derived[position],
                    rule.premises[position],
                    current,
                    item,
                    lambda extended: step(position + 1, extended),
                    *path,
                    "rule",
                    index,
                    "premise",
                    position,
                )

            return step(0, positions(index))

        if len(group.rules) == 1:
            return match_rule(group.rules[0])
        rule_alternatives = TensorValue(
            items=tuple(_int(index) for index in range(len(group.rules))),
            result_type=tensor_type(
                INT, (IndexLiteral(value=len(group.rules), sort=NAT),)
            ),
        )

        return self.bind(
            "rule",
            INT,
            self.choose(
                rule_alternatives,
                INT,
                IndexLiteral(value=len(group.rules), sort=NAT),
                *path,
                "rule",
            ),
            lambda selected: self._choice_dispatch(
                selected,
                len(group.rules),
                lambda position: match_rule(group.rules[position]),
                lambda: self.fail(item, *path, "rule", "none"),
            ),
        )

    def choose_position(self, *path: str | int) -> Perform:
        """Choose an integer below the extent.

        Parameters
        ----------
        *path : str | int
            The request's path.

        Returns
        -------
        Perform
            The request, resumed once per integer ``0 .. n - 1``.
        """
        index = self.system.local("k", INT)
        return self.choose(
            Comprehension(
                binder=index,
                extent=self.extent,
                body=Var(local=index),
                result_type=tensor_type(INT, (self.extent,)),
            ),
            INT,
            self.extent,
            *path,
        )

    def closed(self, repeats: Local | None, base: Local) -> Computation:
        """Answer a derived item extended by a chain of unary rules.

        Parameters
        ----------
        repeats : Local | None
            How often a chain may revisit an item, for a cyclic system.
        base : Local
            The item derived without a trailing unary rule.

        Returns
        -------
        Computation
            The item itself without unary rules, else the closure's
            answer starting from it.
        """
        system = self.system
        if not system.closes:
            return Return(value=Var(local=base))
        if not system.chained:
            return self.call(system.name("close"), (Var(local=base),))
        assert repeats is not None
        nil = ConstructorValue(
            constructor=system.chain_constructors["nil"].id,
            static_arguments=(),
            fields=(),
            result_type=system.chain,
        )
        chain = ConstructorValue(
            constructor=system.chain_constructors["cons"].id,
            static_arguments=(),
            fields=(Var(local=base), nil),
            result_type=system.chain,
        )
        return self.call(
            system.name("close"), (Var(local=repeats), chain, Var(local=base))
        )

    def closure(self, signature: ComputationSignature) -> NamedComputation:
        """Extend an item by a chain of unary rules.

        The computation answers the item itself, or applies a unary rule
        to it and recurs on the conclusion. In a cyclic system it
        carries the chain of items visited and refuses a conclusion that
        the chain already holds more often than the repeat bound allows,
        so every chain is finite and the bound counts how often a chain
        may traverse a cycle.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.

        Returns
        -------
        NamedComputation
            The computation.
        """
        system = self.system
        item = system.item
        current = Local(name="current", type=item)
        if system.chained:
            repeats: Local | None = Local(name="repeats", type=INT)
            chain: Local | None = Local(name="chain", type=system.chain)
            parameters: tuple[Local, ...] = (repeats, chain, current)
        else:
            repeats = chain = None
            parameters = (current,)
        rules = system.closure
        alternatives = TensorValue(
            items=tuple(_int(index) for index in range(-1, len(rules))),
            result_type=tensor_type(
                INT, (IndexLiteral(value=len(rules) + 1, sort=NAT),)
            ),
        )

        def onward(conclusion: Value) -> Computation:
            """Recur on a unary rule's conclusion.

            Parameters
            ----------
            conclusion : Value
                The conclusion.

            Returns
            -------
            Computation
                The closure from the conclusion on.
            """
            if repeats is None or chain is None:
                return self.call(signature.name, (conclusion,))

            def counted(following: Local) -> Computation:
                """Count the conclusion in the chain, then recur or refuse.

                Parameters
                ----------
                following : Local
                    The conclusion.

                Returns
                -------
                Computation
                    The bounded recursion.
                """
                assert repeats is not None and chain is not None
                bound, visited = repeats, chain
                extended = ConstructorValue(
                    constructor=system.chain_constructors["cons"].id,
                    static_arguments=(),
                    fields=(Var(local=following), Var(local=visited)),
                    result_type=system.chain,
                )
                return self.bind(
                    "seen",
                    INT,
                    self.call(
                        system.name("count"), (Var(local=following), Var(local=visited))
                    ),
                    lambda seen: If(
                        condition=self.primitive(
                            "le_int", Var(local=seen), Var(local=bound)
                        ),
                        then=self.call(
                            signature.name,
                            (Var(local=bound), extended, Var(local=following)),
                        ),
                        otherwise=self.fail(item, "close", "repeat"),
                    ),
                )

            return self.bind("following", item, Return(value=conclusion), counted)

        def apply(position: int) -> Computation:
            """Apply one unary rule to the current item.

            Parameters
            ----------
            position : int
                The rule's position among the unary rules.

            Returns
            -------
            Computation
                The match and the recursion on the conclusion.
            """
            index = rules[position]
            rule = system.rules[index]
            return self.match(
                current,
                rule.premises[0],
                {},
                item,
                lambda bindings: self.conclude(index, rule, bindings, onward),
                "close",
                position,
            )

        body = self.bind(
            "step",
            INT,
            self.choose(
                alternatives,
                INT,
                IndexLiteral(value=len(rules) + 1, sort=NAT),
                "close",
                "choose",
            ),
            lambda chosen: If(
                condition=self.primitive("eq_int", Var(local=chosen), _int(-1)),
                then=Return(value=Var(local=current)),
                otherwise=self._choice_dispatch(
                    chosen, len(rules), apply, lambda: self.fail(item, "close", "none")
                ),
            ),
        )
        return self.computation(signature, parameters, body)

    def chain_count(self, signature: ComputationSignature) -> NamedComputation:
        """How often an item occurs in a chain.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.

        Returns
        -------
        NamedComputation
            The computation, comparing by the family's structural
            equality.
        """
        system = self.system
        item = Local(name="item", type=system.item)
        chain = Local(name="chain", type=system.chain)
        nil = system.chain_constructors["nil"]
        cons = system.chain_constructors["cons"]
        head = system.local("head", system.item)
        tail = system.local("tail", system.chain)
        cons_body = self.bind(
            "same",
            BOOL,
            self.call(system.name("eq"), (Var(local=item), Var(local=head))),
            lambda same: self.bind(
                "rest",
                INT,
                self.call(signature.name, (Var(local=item), Var(local=tail))),
                lambda rest: If(
                    condition=Var(local=same),
                    then=Return(
                        value=self.primitive("add_int", Var(local=rest), _int(1))
                    ),
                    otherwise=Return(value=Var(local=rest)),
                ),
            ),
        )
        branches = tuple(
            CaseBranch(
                constructor=constructor.id,
                static_arguments=(),
                fields=fields,
                body=body,
                scope=StaticScopeId.owned(
                    self.module,
                    declaration_of((*self.path, "count")),
                    (*self.path, "count"),
                    "branch",
                    position,
                    constructor.id,
                ),
            )
            for position, (constructor, fields, body) in enumerate(
                ((nil, (), Return(value=_int(0))), (cons, (head, tail), cons_body))
            )
        )
        body = Case(
            scrutinee=Var(local=chain),
            motive=CaseMotive(indices=(), result_type=INT),
            branches=branches,
        )
        return self.computation(signature, (item, chain), body)

    def frame_slots(self, head: str) -> list[int]:
        """The position slots of a head symbol, in slot order.

        Parameters
        ----------
        head : str
            The symbol.

        Returns
        -------
        list[int]
            The indices of its ``Int`` slots.
        """
        return [
            index
            for index, sort in enumerate(self.system.symbols[head])
            if sort == "int"
        ]

    def frame_width(self) -> int:
        """The most position slots any head symbol has.

        Returns
        -------
        int
            The number of frame arguments the derivation takes.
        """
        return max(len(self.frame_slots(head)) for head in self.system.heads)

    def choose_boundary(
        self, then: Callable[[Local], Computation], *path: str | int
    ) -> Computation:
        """Choose a sentence boundary, an integer from zero to the extent.

        Parameters
        ----------
        then : Callable[[Local], Computation]
            What to run with the chosen boundary.
        *path : str | int
            The choice's path.

        Returns
        -------
        Computation
            The choice: zero, or one more than an integer below the
            extent.
        """
        return self.bind("boundary", INT, self.boundary(*path), then)

    def boundary(self, *path: str | int) -> Computation:
        """Choose any sentence boundary, an integer from zero to the extent.

        Parameters
        ----------
        *path : str | int
            The choice's path.

        Returns
        -------
        Computation
            Zero, or one more than an integer below the extent.
        """
        sides = TensorValue(
            items=(_int(0), _int(1)),
            result_type=tensor_type(INT, (IndexLiteral(value=2, sort=NAT),)),
        )
        return self.bind(
            "side",
            INT,
            self.choose(sides, INT, IndexLiteral(value=2, sort=NAT), *path, "side"),
            lambda side: If(
                condition=self.primitive("eq_int", Var(local=side), _int(0)),
                then=Return(value=_int(0)),
                otherwise=self.bind(
                    "offset",
                    INT,
                    self.choose_position(*path, "offset"),
                    lambda offset: Return(
                        value=self.primitive("add_int", Var(local=offset), _int(1))
                    ),
                ),
            ),
        )

    def choose_between(
        self,
        low: Value,
        high: Value,
        then: Callable[[Local], Computation],
        *path: str | int,
    ) -> Computation:
        """Choose a sentence boundary that may lie between two others.

        The choice offers ``low + k`` for every ``k`` below the extent,
        which covers every boundary from ``low`` to ``high`` unless the
        two are the sentence's own ends; only then does it offer every
        boundary. Candidates outside the range are left for the caller's
        order check to refuse.

        Parameters
        ----------
        low : Value
            The least boundary the caller accepts.
        high : Value
            The greatest.
        then : Callable[[Local], Computation]
            What to run with the chosen boundary.
        *path : str | int
            The choice's path.

        Returns
        -------
        Computation
            The choice.
        """
        offset = self.bind(
            "offset",
            INT,
            self.choose_position(*path, "offset"),
            lambda chosen: Return(
                value=self.primitive("add_int", low, Var(local=chosen))
            ),
        )
        boundary = If(
            condition=self.primitive(
                "lt_int", self.primitive("sub_int", high, low), self.length()
            ),
            then=offset,
            otherwise=self.bind(
                "any",
                INT,
                self.boundary(*path, "any"),
                lambda any_: Return(value=Var(local=any_)),
            ),
        )
        return self.bind("boundary", INT, boundary, then)

    def yield_derivation(self, signature: ComputationSignature) -> NamedComputation:
        """Derive an item from its head and the positions of its yield.

        A lexical system whose items are not all spans, such as a
        multiple context-free grammar, derives an item given its head
        symbol and its frame, the values of its position slots, read in
        pairs as the components of its yield. An axiom is the item over
        a one-token span; a rule whose conclusion has the head binds its
        conclusion's positions to the frame, chooses the positions inside
        each component where its premises' components meet, in order,
        and derives each premise from its own head and frame. Every
        derivable item covers at least one token with components that run
        forward, so a frame that does not is refused at once; the rules
        are linear, so a rule with several premises derives each over
        fewer tokens than its conclusion's, and the unary rules form no
        cycle, so the recursion is finite.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.

        Returns
        -------
        NamedComputation
            The computation.
        """
        system = self.system
        item = system.item
        width = self.frame_width()
        head = Local(name="head", type=INT)
        frame = tuple(Local(name=f"p{index}", type=INT) for index in range(width))
        tokens = Local(name="tokens", type=self.inputs(signature)[-1])
        parameters = (head, *frame, tokens)

        def recursion(symbol: str, values: list[Value]) -> Call:
            """Derive an item with a head and a frame.

            Parameters
            ----------
            symbol : str
                The head symbol.
            values : list[Value]
                The frame's values, in slot order.

            Returns
            -------
            Call
                The recursive call.
            """
            padded = [*values, *([_int(0)] * (width - len(values)))]
            return self.call(
                signature.name,
                (_int(system.heads.index(symbol)), *padded, Var(local=tokens)),
            )

        def value_of(node: _Node, bindings: dict[str, Local]) -> Value:
            """The value of a yield position under bindings.

            Parameters
            ----------
            node : _Node
                A variable's name or a literal.
            bindings : dict[str, Local]
                The variables' values.

            Returns
            -------
            Value
                The position.
            """
            return _int(node) if isinstance(node, int) else Var(local=bindings[node])

        def rule_body(index: int, rule: _Rule, symbol: str) -> Computation:
            """Derive the head's item by one rule.

            Parameters
            ----------
            index : int
                The rule's index.
            rule : _Rule
                The rule, whose conclusion has the head.
            symbol : str
                The head symbol.

            Returns
            -------
            Computation
                The frame binding, the choice of the inner positions, the
                premises' derivations, and the rule's match.
            """
            path: tuple[str | int, ...] = ("derive", "rule", index)
            if _has_positions(system, rule.conclusion):
                plan = _yield_plan(system, rule)
                assert not isinstance(plan, str)
                paths, loose = plan
                conclusion = _components(system, rule.conclusion)
                assert not isinstance(conclusion, str)
            else:
                # An erasing rule: every premise position ranges over
                # the sentence.
                paths, loose = (), tuple(self.position_variables(rule))
                conclusion = []
            checks: list[Value] = []
            bound: dict[str, Local] = {}
            for position, (start, end) in enumerate(conclusion):
                for offset, node in ((0, start), (1, end)):
                    given = frame[2 * position + offset]
                    if isinstance(node, int):
                        checks.append(
                            self.primitive("eq_int", Var(local=given), _int(node))
                        )
                    elif node in bound:
                        checks.append(
                            self.primitive(
                                "eq_int", Var(local=bound[node]), Var(local=given)
                            )
                        )
                    else:
                        bound[node] = given
            low: Value = Var(local=frame[0]) if conclusion else _int(0)
            high: Value = Var(local=frame[0]) if conclusion else self.length()
            for position in range(1, 2 * len(conclusion)):
                low = self.primitive("min_int", low, Var(local=frame[position]))
                high = self.primitive("max_int", high, Var(local=frame[position]))
            steps: list[tuple[_Node, _Node, _Node]] = [
                (component[step - 1], component[step], component[-1])
                for component in paths
                for step in range(1, len(component) - 1)
            ]
            group = _Group(
                arity=len(rule.premises),
                spans=(),
                splits=(),
                rules=[(index, rule)],
                names={},
            )

            def inner(position: int, current: dict[str, Local]) -> Computation:
                """Place the positions inside each component, in order.

                Parameters
                ----------
                position : int
                    The next inner position.
                current : dict[str, Local]
                    The position bindings so far.

                Returns
                -------
                Computation
                    The choices, innermost the loose positions.
                """
                if position == len(steps):
                    return spread(0, current)
                previous, node, end = steps[position]
                after = value_of(previous, current)
                before = value_of(end, current)

                def placed(chosen: Value, extended: dict[str, Local]) -> Computation:
                    """Check that a position lies in order, then continue.

                    Parameters
                    ----------
                    chosen : Value
                        The position.
                    extended : dict[str, Local]
                        The bindings with it.

                    Returns
                    -------
                    Computation
                        The check and the rest.
                    """
                    return If(
                        condition=self.primitive(
                            "and",
                            self.primitive("le_int", after, chosen),
                            self.primitive("le_int", chosen, before),
                        ),
                        then=inner(position + 1, extended),
                        otherwise=self.fail(item, *path, "order", position),
                    )

                if isinstance(node, int) or node in current:
                    return placed(value_of(node, current), current)
                return self.choose_between(
                    after,
                    before,
                    lambda chosen: placed(Var(local=chosen), {**current, node: chosen}),
                    *path,
                    "position",
                    node,
                )

            def spread(position: int, current: dict[str, Local]) -> Computation:
                """Choose the positions only an empty premise component has.

                Parameters
                ----------
                position : int
                    The next such position.
                current : dict[str, Local]
                    The position bindings so far.

                Returns
                -------
                Computation
                    The choices, innermost the premises.
                """
                if position == len(loose):
                    return If(
                        condition=nonempty(current),
                        then=premises(0, [], current),
                        otherwise=self.fail(item, *path, "premises"),
                    )
                name = loose[position]
                if name in current:
                    return spread(position + 1, current)
                return self.choose_boundary(
                    lambda chosen: If(
                        condition=self.primitive(
                            "and",
                            self.primitive("le_int", low, Var(local=chosen)),
                            self.primitive("le_int", Var(local=chosen), high),
                        ),
                        then=spread(position + 1, {**current, name: chosen}),
                        otherwise=self.fail(item, *path, "loose", name),
                    ),
                    *path,
                    "position",
                    name,
                )

            def premises(
                position: int, derived: list[Local], current: dict[str, Local]
            ) -> Computation:
                """Derive the premises from a position on.

                Parameters
                ----------
                position : int
                    The next premise.
                derived : list[Local]
                    The premises derived so far.
                current : dict[str, Local]
                    The position bindings.

                Returns
                -------
                Computation
                    The derivations, innermost the rule's match.
                """
                if position == len(rule.premises):
                    return self.apply_group(
                        group,
                        derived,
                        lambda _: dict(current),
                        lambda value: Return(value=value),
                        *path,
                    )
                pattern = rule.premises[position]
                values: list[Value] = []
                if _has_positions(system, pattern):
                    components = _components(system, pattern)
                    assert not isinstance(components, str)
                    values = [
                        value_of(node, current)
                        for component in components
                        for node in component
                    ]
                return self.bind(
                    "premise",
                    item,
                    recursion(_head(pattern), values),
                    lambda value: premises(position + 1, [*derived, value], current),
                )

            def nonempty(current: dict[str, Local]) -> Value:
                """Whether every premise's frame runs forward over a token.

                Checked before any premise is derived: every derivable item
                covers a token, and the premises' tokens add up to the
                conclusion's, so each premise covers fewer than it does.

                Parameters
                ----------
                current : dict[str, Local]
                    The position bindings.

                Returns
                -------
                Value
                    The test.
                """
                condition: Value = LiteralValue(value=True, type=BOOL)
                for pattern in rule.premises:
                    if not _has_positions(system, pattern):
                        continue
                    components = _components(system, pattern)
                    assert not isinstance(components, str)
                    covered: Value = _int(0)
                    for start, end in components:
                        low_end = value_of(start, current)
                        high_end = value_of(end, current)
                        condition = self.primitive(
                            "and",
                            condition,
                            self.primitive("le_int", low_end, high_end),
                        )
                        covered = self.primitive(
                            "add_int",
                            covered,
                            self.primitive("sub_int", high_end, low_end),
                        )
                    condition = self.primitive(
                        "and", condition, self.primitive("lt_int", _int(0), covered)
                    )
                return condition

            body = inner(0, dict(bound))
            if not checks:
                return body
            condition = checks[0]
            for check in checks[1:]:
                condition = self.primitive("and", condition, check)
            return If(
                condition=condition,
                then=body,
                otherwise=self.fail(item, *path, "frame"),
            )

        def head_body(symbol: str) -> Computation:
            """Derive an item with one head: an axiom or a rule concluding it.

            Parameters
            ----------
            symbol : str
                The head symbol.

            Returns
            -------
            Computation
                The frame's check and the choice among the head's
                derivations.
            """
            components = len(self.frame_slots(symbol)) // 2
            concluding = [
                (index, system.rules[index])
                for index in system.live
                if _head(system.rules[index].conclusion) == symbol
            ]
            options: list[Callable[[], Computation]] = []
            if symbol == SPAN:
                options.append(
                    lambda: If(
                        condition=self.primitive(
                            "eq_int",
                            Var(local=frame[1]),
                            self.primitive("add_int", Var(local=frame[0]), _int(1)),
                        ),
                        then=self.call(
                            system.name("axiom"),
                            (Var(local=frame[0]), Var(local=tokens)),
                        ),
                        otherwise=self.fail(item, "derive", "axiom", "span"),
                    )
                )
            for index, rule in concluding:
                options.append(
                    lambda index=index, rule=rule: rule_body(index, rule, symbol)
                )
            if not options:
                return self.fail(item, "derive", "head", symbol)

            def dispatch(chosen: Local, position: int) -> Computation:
                """Select the chosen derivation by position.

                Parameters
                ----------
                chosen : Local
                    The chosen position.
                position : int
                    The derivation tested here.

                Returns
                -------
                Computation
                    The chain of tests from this derivation on.
                """
                if position == len(options) - 1:
                    return options[position]()
                return If(
                    condition=self.primitive(
                        "eq_int", Var(local=chosen), _int(position)
                    ),
                    then=options[position](),
                    otherwise=dispatch(chosen, position + 1),
                )

            if len(options) == 1:
                derivations = options[0]()
            else:
                derivations = self.bind(
                    "derivation",
                    INT,
                    self.choose(
                        TensorValue(
                            items=tuple(_int(index) for index in range(len(options))),
                            result_type=tensor_type(
                                INT, (IndexLiteral(value=len(options), sort=NAT),)
                            ),
                        ),
                        INT,
                        IndexLiteral(value=len(options), sort=NAT),
                        "derive",
                        "head",
                        symbol,
                    ),
                    lambda chosen: dispatch(chosen, 0),
                )
            if not components:
                return derivations
            covered: Value = _int(0)
            forward: Value = LiteralValue(value=True, type=BOOL)
            for position in range(components):
                start, end = (
                    Var(local=frame[2 * position]),
                    Var(local=frame[2 * position + 1]),
                )
                forward = self.primitive(
                    "and", forward, self.primitive("le_int", start, end)
                )
                covered = self.primitive(
                    "add_int", covered, self.primitive("sub_int", end, start)
                )
            return If(
                condition=self.primitive(
                    "and", forward, self.primitive("lt_int", _int(0), covered)
                ),
                then=derivations,
                otherwise=self.fail(item, "derive", "head", symbol, "frame"),
            )

        def heads(position: int) -> Computation:
            """Dispatch on the requested head.

            Parameters
            ----------
            position : int
                The head tested here.

            Returns
            -------
            Computation
                The chain of tests from this head on.
            """
            if position == len(system.heads):
                return self.fail(item, "derive", "head", "none")
            return If(
                condition=self.primitive("eq_int", Var(local=head), _int(position)),
                then=head_body(system.heads[position]),
                otherwise=heads(position + 1),
            )

        return self.computation(signature, parameters, heads(0))

    def length(self) -> Value:
        """The sentence's length, the extent counted as a sum of ones.

        Returns
        -------
        Value
            The length.
        """
        return Reduction(
            operator="sum",
            value=Comprehension(
                binder=self.system.local("k", INT),
                extent=self.extent,
                body=_int(1),
                result_type=tensor_type(INT, (self.extent,)),
            ),
            result_type=INT,
        )

    def yield_root(self, tokens: Local) -> Computation:
        """Derive a goal item of a yield-directed system.

        A goal span covers the whole sentence, so its frame is the
        sentence's bounds, as the agenda engine's goal spans are. A goal
        item headed by the start symbol has any frame whose components
        lie in the sentence; without a start symbol every head is a goal
        head.

        Parameters
        ----------
        tokens : Local
            The sentence.

        Returns
        -------
        Computation
            The derivation of a candidate goal item.
        """
        system = self.system
        item = system.item
        width = self.frame_width()
        start = system.start
        roots: list[str] = []
        if start is None:
            roots = list(system.heads)
        else:
            if start in system.constructors and not system.constructors[start].fields:
                roots.append(SPAN)
            if start in system.heads and start not in roots:
                roots.append(start)

        def derive(symbol: str, values: list[Value]) -> Call:
            """Call the derivation on a head and a frame.

            Parameters
            ----------
            symbol : str
                The head.
            values : list[Value]
                The frame.

            Returns
            -------
            Call
                The call.
            """
            padded = [*values, *([_int(0)] * (width - len(values)))]
            return self.call(
                system.name("derive"),
                (_int(system.heads.index(symbol)), *padded, Var(local=tokens)),
            )

        def root(symbol: str) -> Computation:
            """Derive a goal candidate with one head.

            Parameters
            ----------
            symbol : str
                The head.

            Returns
            -------
            Computation
                The derivation.
            """
            if symbol == SPAN:
                return derive(SPAN, [_int(0), self.length()])
            slots = self.frame_slots(symbol)

            def frame(values: list[Value]) -> Computation:
                """Choose the frame's values, then derive.

                Parameters
                ----------
                values : list[Value]
                    The values chosen so far.

                Returns
                -------
                Computation
                    The choices, innermost the derivation.
                """
                if len(values) == len(slots):
                    return derive(symbol, values)
                return self.choose_boundary(
                    lambda chosen: frame([*values, Var(local=chosen)]),
                    "entry",
                    "frame",
                    symbol,
                    len(values),
                )

            return frame([])

        if not roots:
            return self.fail(item, "entry", "root")
        if len(roots) == 1:
            return root(roots[0])

        def dispatch(chosen: Local, position: int) -> Computation:
            """Select the chosen root head.

            Parameters
            ----------
            chosen : Local
                The chosen position.
            position : int
                The head tested here.

            Returns
            -------
            Computation
                The chain of tests from this head on.
            """
            if position == len(roots) - 1:
                return root(roots[position])
            return If(
                condition=self.primitive("eq_int", Var(local=chosen), _int(position)),
                then=root(roots[position]),
                otherwise=dispatch(chosen, position + 1),
            )

        return self.bind(
            "root",
            INT,
            self.choose(
                TensorValue(
                    items=tuple(_int(index) for index in range(len(roots))),
                    result_type=tensor_type(
                        INT, (IndexLiteral(value=len(roots), sort=NAT),)
                    ),
                ),
                INT,
                IndexLiteral(value=len(roots), sort=NAT),
                "entry",
                "root",
            ),
            lambda chosen: dispatch(chosen, 0),
        )

    def rule_groups(self) -> list[_Group]:
        """Group the rules by the shape of their premises.

        Returns
        -------
        list[_Group]
            For a span-shaped system, one group per pattern of premise
            spans relative to the conclusion's, the conclusion's start
            and end normalized to ``L`` and ``R`` and each further
            position to ``k0``, ``k1``, and so on in order of first
            occurrence; otherwise one group per premise count.
        """
        groups: dict[tuple[object, ...], _Group] = {}
        for index, rule in enumerate(self.system.rules):
            if not self.system.span_shaped_cell[0]:
                key: tuple[object, ...] = (len(rule.premises),)
                spans: tuple[tuple[str, str], ...] = ()
                names: dict[str, str] = {}
            else:
                conclusion = rule.conclusion
                assert isinstance(conclusion, _App)
                first, second = conclusion.args[0], conclusion.args[1]
                assert isinstance(first, _Wild) and isinstance(second, _Wild)
                names = {first.name: "L", second.name: "R"}
                for name in self.position_variables(rule):
                    if name not in names:
                        names[name] = f"k{len(names) - 2}"
                spans_list: list[tuple[str, str]] = []
                for premise in rule.premises:
                    assert isinstance(premise, _App)
                    low, high = premise.args[0], premise.args[1]
                    assert isinstance(low, _Wild) and isinstance(high, _Wild)
                    spans_list.append((names[low.name], names[high.name]))
                spans = tuple(spans_list)
                key = spans
            group = groups.get(key)
            if group is None:
                splits = tuple(
                    name
                    for name in dict.fromkeys(
                        normalized for span in spans for normalized in span
                    )
                    if name not in ("L", "R")
                )
                group = _Group(
                    arity=len(rule.premises),
                    spans=spans,
                    splits=splits,
                    rules=[],
                    names={},
                )
                groups[key] = group
            group.rules.append((index, rule))
            group.names[index] = names
        return list(groups.values())

    def position_variables(self, rule: _Rule) -> list[str]:
        """The variables a rule uses in integer slots, in first-occurrence order.

        Parameters
        ----------
        rule : _Rule
            The rule.

        Returns
        -------
        list[str]
            The names.
        """
        return _rule_positions(self.system, rule)

    def shown(self, local: Local, then: Callable[[Value], Computation]) -> Computation:
        """Render a matched value, then continue with its text.

        Parameters
        ----------
        local : Local
            An item, a data value, an integer or a string.
        then : Callable[[Value], Computation]
            What to run with the text: an integer in decimal, a string
            quoted, and a constructor with its fields rendered likewise.

        Returns
        -------
        Computation
            The rendering, innermost the continuation.
        """
        if local.type == INT:
            return then(self.primitive("int_to_string", Var(local=local)))
        if local.type == STRING:
            return then(self.primitive("quote_string", Var(local=local)))
        return self.bind(
            "text",
            STRING,
            self.call(self.system.term_names(local.type, "show"), (Var(local=local),)),
            lambda text: then(Var(local=text)),
        )

    def rule_weight(
        self,
        rule: _Rule,
        index: int,
        bindings: dict[str, Local],
        continue_with: Callable[[Value], Computation],
    ) -> Computation:
        """Read a rule's learned weight on its bindings, then continue.

        The weight is keyed by the rule's name and its non-position
        bindings (categories and logical forms) rendered in name order,
        which is the keying the agenda engine uses: chart positions
        never enter the key, so one weight serves the rule at every
        position and sentence length, and neither does a value the rule
        reads only through a view. A bounded rule's raw parameter is
        mapped below zero, and a parented rule adds its parent's weight
        on the same bindings.

        Parameters
        ----------
        rule : _Rule
            The rule.
        index : int
            The rule's index.
        bindings : dict[str, Local]
            The complete bindings.
        continue_with : Callable[[Value], Computation]
            What to run with the weight, a carrier value.

        Returns
        -------
        Computation
            The reads, innermost the continuation.
        """
        keyed = {
            binder.name
            for binder in rule.presented.rule.written
            if not (isinstance(binder, IndexBinder) and binder.sort == NAT)
        }
        # A rule a refinement inherits reads its base rule's weight, on the
        # forgetful images of its bindings, under the base's parameter
        # names.
        inherited = rule.source.weight_source
        source_system = (
            self.elaborator._deductions[inherited.deduction]
            if inherited is not None and inherited.deduction
            else self.system
        )
        crossing = source_system is not self.system
        by_name = {item.source.name: item for item in source_system.rules}
        target = by_name[inherited.rule] if inherited is not None else rule
        forget = member_name(member_name(self.system.decl.name, "Item"), "forget")
        names = sorted(name for name in bindings if name in keyed)

        def render(
            position: int, rendered: list[Value], then: Callable[[Value], Computation]
        ) -> Computation:
            """Render the bindings from a position on into one key suffix.

            Parameters
            ----------
            position : int
                The next binding.
            rendered : list[Value]
                The bindings rendered so far.
            then : Callable[[Value], Computation]
                What to run with the suffix.

            Returns
            -------
            Computation
                The renders, innermost the continuation.
            """
            if position == len(names):
                suffix: Value = _string("")
                for part_index, part in enumerate(rendered):
                    if part_index:
                        suffix = self.primitive("concat", suffix, _string("|"))
                    suffix = self.primitive("concat", suffix, part)
                return then(suffix)
            local = bindings[names[position]]
            value: Value = Var(local=local)
            # Data is the same value in the deduction a rule is inherited
            # from; only an item has a forgetful image.
            if not crossing or local.type != self.system.item:
                return self.shown(
                    local, lambda text: render(position + 1, [*rendered, text], then)
                )
            return self.bind(
                "forgotten",
                source_system.item,
                self.call_computation(forget, (value,)),
                lambda forgotten: self.bind(
                    "text",
                    STRING,
                    self.call_computation(
                        source_system.name("show"), (Var(local=forgotten),)
                    ),
                    lambda text: render(
                        position + 1, [*rendered, Var(local=text)], then
                    ),
                ),
            )

        bounded = [
            item
            for item in source_system.rules
            if item.bounded and (item.learnable or item.parent is not None)
        ]
        cap = math.log(len(bounded)) if len(bounded) > 1 else 0.0

        def own(
            chain: _Rule, suffix: Value, then: Callable[[Value], Computation]
        ) -> Computation:
            """Read one rule's own weight on the bindings, then continue.

            Parameters
            ----------
            chain : _Rule
                The rule.
            suffix : Value
                The rendered bindings.
            then : Callable[[Value], Computation]
                What to run with the weight, a ``Real``.

            Returns
            -------
            Computation
                The read, or the identity when the rule learns nothing.
            """
            if not chain.learnable:
                return then(LiteralValue(value=0.0, type=REAL))
            member = self.parameter_name_of(source_system, chain.weight_member)
            key: Value = (
                member
                if chain.presented.shared is not None
                else self.primitive("concat", member, suffix)
            )

            def bounded_or_raw(raw: Local) -> Value:
                """The rule's weight from its raw parameter.

                Parameters
                ----------
                raw : Local
                    The parameter.

                Returns
                -------
                Value
                    ``-softplus(raw) - log(n)`` for a bounded rule, the
                    parameter itself otherwise.
                """
                if not chain.bounded:
                    return Var(local=raw)
                return self.primitive(
                    "sub_real",
                    self.primitive(
                        "neg_real", self.primitive("softplus", Var(local=raw))
                    ),
                    LiteralValue(value=cap, type=REAL),
                )

            return self.bind(
                "raw",
                REAL,
                self.parameter(
                    key, "derive", "rule", index, "parameter", chain.source.name
                ),
                lambda raw: then(bounded_or_raw(raw)),
            )

        def chain(
            current: _Rule, suffix: Value, total: Value, seen: set[str]
        ) -> Computation:
            """Add the parent chain's weights to a running total.

            Parameters
            ----------
            current : _Rule
                The rule whose parent is read next.
            suffix : Value
                The rendered bindings.
            total : Value
                The weight so far.
            seen : set[str]
                The rules read, to refuse a cycle.

            Returns
            -------
            Computation
                The reads, innermost the continuation with the total.
            """
            if current.parent is None:
                return continue_with(self.weight_of(total))
            if current.parent in seen:
                self.elaborator._fail(
                    rule.source,
                    f"rule {rule.source.name!r}: parent chain cycles at "
                    f"{current.parent!r}",
                    code="qiec-program",
                )
            parent = by_name[current.parent]
            return own(
                parent,
                suffix,
                lambda weight: chain(
                    parent,
                    suffix,
                    self.primitive("add_real", total, weight),
                    seen | {parent.source.name},
                ),
            )

        return render(
            0,
            [],
            lambda suffix: own(
                target,
                suffix,
                lambda weight: chain(target, suffix, weight, {target.source.name}),
            ),
        )

    def production_weight(
        self,
        key: ProductionKey,
        continue_with: Callable[[Value], Computation],
    ) -> Computation:
        """Read a production's weight, an element of the carrier, then continue.

        Parameters
        ----------
        key : ProductionKey
            The production's address.
        continue_with : Callable[[Value], Computation]
            What to run with the weight.

        Returns
        -------
        Computation
            The reads, innermost the continuation.
        """
        return self.production_log_probability(
            key, lambda real: continue_with(self.weight_of(real))
        )

    def production_log_probability(
        self,
        key: ProductionKey,
        continue_with: Callable[[Value], Computation],
    ) -> Computation:
        """Read a production's log-probability in its group, then continue.

        The production's group holds every rule and lexicon entry that
        rewrites its left-hand side. In the weighted variant the
        production's log-probability is its entry of the table the
        program supplies. Otherwise each member's free log-weight is its
        learned parameter, read under the name the agenda engine keys it
        by, or zero for a member that is not learnable, and the
        production's weight is its own free log-weight minus the group's
        log-sum-exp, which the group's normalizer computation answers:
        the entry of the group's ``log_softmax`` the agenda engine reads.

        Parameters
        ----------
        key : ProductionKey
            The production's address.
        continue_with : Callable[[Value], Computation]
            What to run with the log-probability, a ``Real``.

        Returns
        -------
        Computation
            The reads, innermost the continuation.
        """
        system = self.system
        index, group = next(
            (index, group)
            for index, group in enumerate(system.groups_cell[0])
            if any(production.key == key for production in group.productions)
        )
        if len(group.productions) == 1:
            # A production alone in its group has probability one.
            return continue_with(LiteralValue(value=0.0, type=REAL))
        if self.table is not None:
            entry = Gather(
                value=Var(local=self.table),
                index=_int(system.table[key]),
                result_type=REAL,
            )
            return continue_with(entry)
        production = next(item for item in group.productions if item.key == key)
        if not any(member.free for member in group.productions):
            # Every member has free log-weight zero: a uniform group.
            return continue_with(
                LiteralValue(value=-math.log(len(group.productions)), type=REAL)
            )

        def normalized(own: Value) -> Computation:
            """Subtract the group's log-sum-exp from the own free weight.

            Parameters
            ----------
            own : Value
                The production's free log-weight.

            Returns
            -------
            Computation
                The normalizer's call, then the continuation.
            """
            return self.bind(
                "normalizer",
                REAL,
                self.call(system.name(f"lhs{index}"), ()),
                lambda normalizer: continue_with(
                    self.primitive("sub_real", own, Var(local=normalizer))
                ),
            )

        return self.free_weight(
            production,
            normalized,
            "productions",
            group.label,
            "parameter",
        )

    def free_weight(
        self,
        production: Production,
        then: Callable[[Value], Computation],
        *path: str | int,
    ) -> Computation:
        """Read a production's free log-weight, then continue.

        The free log-weight is the sum of the production's own learned
        weight and the families it reads, zero for a production with
        neither. A rule a refinement inherits reads its base rule's.

        Parameters
        ----------
        production : Production
            The production.
        then : Callable[[Value], Computation]
            What to run with the free log-weight, a ``Real``.
        *path : str | int
            The reads' origin below the computation.

        Returns
        -------
        Computation
            The reads, innermost the continuation.
        """
        names = self.production_parameters(production)
        if not names:
            return then(LiteralValue(value=0.0, type=REAL))

        def read(position: int, total: Value | None) -> Computation:
            """Read the free log-weights from one name on, summed.

            Parameters
            ----------
            position : int
                The next name.
            total : Value | None
                The weights read so far, summed.

            Returns
            -------
            Computation
                The reads, innermost the continuation.
            """
            if position == len(names):
                assert total is not None
                return then(total)
            return self.bind(
                "free",
                REAL,
                self.parameter(
                    names[position], *path, *((position,) if position else ())
                ),
                lambda free: read(
                    position + 1,
                    Var(local=free)
                    if total is None
                    else self.primitive("add_real", total, Var(local=free)),
                ),
            )

        return read(0, None)

    def production_parameters(
        self, production: Production
    ) -> tuple[ParameterName, ...]:
        """The ``Param`` names a production's free log-weight sums.

        Parameters
        ----------
        production : Production
            The production.

        Returns
        -------
        tuple[ParameterName, ...]
            ``<D>.rule.<r>:`` for a learnable rule (its base's, for a rule a
            refinement inherits), ``<D>.lex.<i>`` for a learnable entry,
            then ``<D>.family.<F>`` for each family an entry reads.
        """
        system = self.system
        if production.kind == "rule":
            rule = next(
                rule
                for rule in system.rules
                if rule.presented.index == production.index
            )
            source = rule.source.weight_source
            if source is not None and source.deduction:
                base = self.elaborator._deductions[source.deduction]
                target = next(r for r in base.rules if r.source.name == source.rule)
                if not target.learnable:
                    return ()
                return (self.parameter_name_of(base, target.weight_member),)
            if not production.learnable:
                return ()
            return (self.parameter_name(rule.weight_member),)
        names = [f"lex.{production.index}"] if production.learnable else []
        names.extend(f"family.{family}" for family in production.families)
        return tuple(self.parameter_name(name) for name in names)

    def normalizer(
        self, signature: ComputationSignature, group: ProductionGroup
    ) -> NamedComputation:
        """The log-sum-exp of one group's free log-weights.

        The free weights are read from ``Param`` (zero for a member that
        is not learnable) and summed stably about their maximum.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.
        group : ProductionGroup
            The group, of several productions.

        Returns
        -------
        NamedComputation
            The computation.
        """

        def read(position: int, values: list[Value]) -> Computation:
            """Read the free log-weights from a member on.

            Parameters
            ----------
            position : int
                The next member.
            values : list[Value]
                The free log-weights read so far.

            Returns
            -------
            Computation
                The reads, innermost the log-sum-exp.
            """
            if position == len(group.productions):
                return Return(value=self.log_sum_exp(values))
            production = group.productions[position]
            return self.free_weight(
                production,
                lambda free: read(position + 1, [*values, free]),
                "normalizers",
                group.label,
                position,
            )

        return self.computation(signature, (), read(0, []))

    def log_sum_exp(self, values: list[Value]) -> Value:
        """``log(sum(exp(v)))`` computed about the largest value.

        Parameters
        ----------
        values : list[Value]
            Reals, at least one.

        Returns
        -------
        Value
            The log-sum-exp, a ``Real``.
        """
        peak = values[0]
        for value in values[1:]:
            peak = self.primitive("max_real", peak, value)
        total: Value | None = None
        for value in values:
            term = self.primitive("exp", self.primitive("sub_real", value, peak))
            total = term if total is None else self.primitive("add_real", total, term)
        assert total is not None
        return self.primitive("add_real", peak, self.primitive("log", total))

    # -- entry ------------------------------------------------------------

    def entry(
        self, signature: ComputationSignature, handlers: _Handlers
    ) -> NamedComputation:
        """The deduction's entry: the inside weight of the goal.

        A cyclic system's entry iterates the closure's repeat bound from
        zero until two successive inside weights agree, exactly or within
        the declared tolerance, or until the number of derivations stops
        growing, and settles the last weight.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.
        handlers : _Handlers
            The deduction's handlers.

        Returns
        -------
        NamedComputation
            The computation, which handles the weight instance with the
            collector and the search instance with the searcher around a
            derivation of the goal, and a cyclic system's settlement
            instance with the settlement around the iteration.
        """
        system = self.system
        parameters = tuple(
            Local(name=name, type=type_)
            for name, type_ in zip(
                ("tokens",) if system.entries else ("axioms", "weights"),
                self.inputs(signature),
                strict=True,
            )
        )
        if not system.chained:
            body = self.bind(
                "inside",
                product_type(system.carrier, INT),
                self.searched(parameters, None, handlers),
                lambda inside: Return(
                    value=Projection(
                        value=Var(local=inside), position=0, result_type=system.carrier
                    )
                ),
            )
            return self.computation(signature, parameters, body)
        inputs = tuple(Var(local=parameter) for parameter in parameters)
        body = self.settled(
            self.bind(
                "first",
                product_type(system.carrier, INT),
                self.call(system.name("inside"), (_int(0), *inputs)),
                lambda first: self.call(
                    system.name("converge"), (_int(1), Var(local=first), *inputs)
                ),
            ),
            handlers,
        )
        return self.computation(signature, parameters, body)

    def settled(self, iteration: Computation, handlers: _Handlers) -> Handle:
        """Handle an iteration's stop with the settlement.

        Parameters
        ----------
        iteration : Computation
            A computation that stops on the ``Settle`` instance.
        handlers : _Handlers
            The deduction's handlers.

        Returns
        -------
        Handle
            The handled iteration, answering its value when its stop
            certifies it.
        """
        assert self.system.settle_cell[0] is not None
        return Handle(
            instance=self.system.settle_cell[0].entry.instance,
            handler=handlers.settle.id,
            computation=iteration,
            static_arguments=(),
        )

    def stop(self, value: Value, certified: Value, residual: Value) -> Perform:
        """Stop an iteration at a value.

        Parameters
        ----------
        value : Value
            The last iterate, an element of the carrier.
        certified : Value
            Whether the stop certifies it, a ``Bool``.
        residual : Value
            The distance of the last two iterates, a ``Real``.

        Returns
        -------
        Perform
            The request on the ``Settle`` instance, answered with the
            value when the stop certifies it.
        """
        assert self.system.settle_cell[0] is not None
        return self.request(
            self.system.settle_cell[0],
            SETTLE_STOP,
            (self.system.carrier,),
            (value, certified, residual),
            self.system.carrier,
            "settle",
        )

    def certified(self, agree: Value, settled: Value) -> Value:
        """Whether a stop certifies its value.

        A stop certifies its value when the iteration found no further
        derivation, so the value sums every derivation; or when the
        carrier's arithmetic is exact and two iterates agree, since a
        fixed point reached from below is the least one. Two iterates
        that agree in rounded arithmetic certify nothing.

        Parameters
        ----------
        agree : Value
            Whether the last two iterates agree, a ``Bool``.
        settled : Value
            Whether the number of derivations stopped growing, a ``Bool``.

        Returns
        -------
        Value
            The certificate, a ``Bool``.
        """
        if self.system.semiring.exact:
            return self.primitive("or", agree, settled)
        return settled

    def semiring_sum(self, values: tuple[Value, ...]) -> Computation:
        """The semiring sum of elements, by the deduction's search.

        Parameters
        ----------
        values : tuple[Value, ...]
            Elements of the carrier; none gives the zero.

        Returns
        -------
        Computation
            A choice among the values under the search and the collector,
            whose answer's weight is their sum in the declared semiring.
        """
        system = self.system
        assert system.handlers_cell[0] is not None
        handlers = system.handlers_cell[0]
        assert system.choice_cell[0] is not None and system.weight_cell[0] is not None
        count = IndexLiteral(value=len(values), sort=NAT)
        alternatives = TensorValue(
            items=values, result_type=tensor_type(system.carrier, (count,))
        )
        chosen = self.bind(
            "chosen",
            system.carrier,
            self.choose(alternatives, system.carrier, count, "sum"),
            lambda chosen: Bind(
                binder=system.local("added", UNIT),
                first=self.add_weight(Var(local=chosen), "sum", "weight"),
                then=Return(value=LiteralValue(value=None, type=UNIT)),
            ),
        )
        return self.bind(
            "sum",
            product_type(system.carrier, INT),
            Handle(
                instance=system.choice_cell[0].entry.instance,
                handler=handlers.search.id,
                computation=Handle(
                    instance=system.weight_cell[0].entry.instance,
                    handler=handlers.collect.id,
                    computation=chosen,
                    static_arguments=(),
                ),
                static_arguments=(),
            ),
            lambda total: Return(
                value=Projection(
                    value=Var(local=total), position=0, result_type=system.carrier
                )
            ),
        )

    def weight_operation(
        self, monoid: WeightMonoid, signature: ComputationSignature
    ) -> NamedComputation:
        """An operation of the weight semiring: the sum or product of its operands.

        Parameters
        ----------
        monoid : WeightMonoid
            ``"sum"`` to fold the operands by the deduction's search,
            ``"product"`` to fold them by its collector.
        signature : ComputationSignature
            The operation's registered signature, whose parameters are the
            operands, all of the carrier.

        Returns
        -------
        NamedComputation
            The operation: with no operands, the identity of its monoid,
            the semiring's zero or unit.
        """
        operands = tuple(
            Local(name=f"operand{position}", type=type_)
            for position, type_ in enumerate(self.inputs(signature))
        )
        values = tuple(Var(local=operand) for operand in operands)
        semiring = self.system.semiring
        body: Computation
        if not values:
            body = Return(
                value=self.element(
                    semiring.zero() if monoid == "sum" else semiring.unit()
                )
            )
        elif monoid == "sum":
            body = self.semiring_sum(values)
        else:
            body = self.semiring_product(values)
        return self.computation(signature, operands, body)

    def semiring_product(self, values: tuple[Value, ...]) -> Computation:
        """The semiring product of elements in order, by the deduction's collector.

        Parameters
        ----------
        values : tuple[Value, ...]
            Elements of the carrier; none gives the unit.

        Returns
        -------
        Computation
            The values added in order under the collector, whose answer's
            weight is their product in the declared semiring.
        """
        system = self.system
        assert system.handlers_cell[0] is not None
        assert system.weight_cell[0] is not None
        body: Computation = Return(value=LiteralValue(value=None, type=UNIT))
        for position, value in reversed(tuple(enumerate(values))):
            body = Bind(
                binder=system.local("added", UNIT),
                first=self.add_weight(value, "product", position),
                then=body,
            )
        return self.bind(
            "product",
            product_type(UNIT, system.carrier),
            Handle(
                instance=system.weight_cell[0].entry.instance,
                handler=system.handlers_cell[0].collect.id,
                computation=body,
                static_arguments=(),
            ),
            lambda total: Return(
                value=Projection(
                    value=Var(local=total), position=1, result_type=system.carrier
                )
            ),
        )

    def inside(
        self, signature: ComputationSignature, handlers: _Handlers
    ) -> NamedComputation:
        """The inside weight of the goal under a repeat bound on chains.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.
        handlers : _Handlers
            The deduction's handlers.

        Returns
        -------
        NamedComputation
            The computation, answering the weight with the number of
            derivations the bound admits.
        """
        repeats = Local(name="repeats", type=INT)
        tokens = Local(name="tokens", type=signature.parameters[1])
        body = self.searched((tokens,), Var(local=repeats), handlers)
        return self.computation(signature, (repeats, tokens), body)

    def convergence(self, signature: ComputationSignature) -> NamedComputation:
        """Raise the repeat bound until the inside weight settles.

        The iteration stops when two successive weights agree, exactly or
        within the declared tolerance, or when the bound admits no more
        derivations than the one below it. In the second case no
        derivation repeats an item that often, so none repeats it more
        often (cut one repetition out of a chain and the chain is still a
        derivation), and the weight sums every derivation.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's registered signature.

        Returns
        -------
        NamedComputation
            The computation, stopping on the ``Settle`` instance.
        """
        system = self.system
        pair = product_type(system.carrier, INT)
        repeats = Local(name="repeats", type=INT)
        previous = Local(name="previous", type=pair)
        tokens = Local(name="tokens", type=signature.parameters[2])

        def part(value: Local, position: int) -> Projection:
            """One component of an inside weight and its count.

            Parameters
            ----------
            value : Local
                The pair.
            position : int
                ``0`` for the weight, ``1`` for the count.

            Returns
            -------
            Projection
                The component.
            """
            return Projection(
                value=Var(local=value),
                position=position,
                result_type=system.carrier if position == 0 else INT,
            )

        def judged(current: Local) -> Computation:
            """Stop at the current weight, or raise the bound again.

            Parameters
            ----------
            current : Local
                The weight and count under the current bound.

            Returns
            -------
            Computation
                The stop or the next iteration.
            """
            agree = self.within_tolerance(part(current, 0), part(previous, 0))
            settled = self.primitive("eq_int", part(current, 1), part(previous, 1))
            return If(
                condition=self.primitive("or", agree, settled),
                then=self.stop(
                    part(current, 0),
                    self.certified(agree, settled),
                    self.residual(part(current, 0), part(previous, 0)),
                ),
                otherwise=self.call(
                    signature.name,
                    (
                        self.primitive("add_int", Var(local=repeats), _int(1)),
                        Var(local=current),
                        Var(local=tokens),
                    ),
                ),
            )

        body = self.bind(
            "current",
            pair,
            self.call(system.name("inside"), (Var(local=repeats), Var(local=tokens))),
            judged,
        )
        return self.computation(signature, (repeats, previous, tokens), body)

    def searched(
        self,
        parameters: tuple[Local, ...],
        repeats: Value | None,
        handlers: _Handlers,
    ) -> Computation:
        """Handle the search and the weights around a derivation of the goal.

        Parameters
        ----------
        parameters : tuple[Local, ...]
            The entry's inputs: the tokens, or the axioms and weights.
        repeats : Value | None
            The repeat bound on unary chains, for a cyclic system.
        handlers : _Handlers
            The deduction's handlers.

        Returns
        -------
        Computation
            The handled derivation, answering the goal's inside weight
            and the number of its derivations.
        """
        system = self.system
        assert system.choice_cell[0] is not None and system.weight_cell[0] is not None
        search_handler, collect_handler = handlers.search, handlers.collect
        item = system.item
        assert system.entries
        length: Value = Reduction(
            operator="sum",
            value=Comprehension(
                binder=system.local("k", INT),
                extent=self.extent,
                body=_int(1),
                result_type=tensor_type(INT, (self.extent,)),
            ),
            result_type=INT,
        )
        if system.by_yield:
            derived = self.yield_root(parameters[0])
        elif system.schema_categories_cell[0]:
            # A schema parser's acyclic unary rules bound every tree's
            # depth by the fuel factor per sentence position.
            fuel_value = length
            for _ in range(system.span_fuel_factor_cell[0] - 1):
                fuel_value = self.primitive("add_int", fuel_value, length)
            assert system.start is not None
            expected = self.constructor(system.start, ())
            derived = self.call(
                system.name("derive"),
                (fuel_value, _int(0), length, expected, Var(local=parameters[0])),
            )
        else:
            prefix = (repeats,) if repeats is not None else ()
            derived = self.call(
                system.name("derive"),
                (*prefix, _int(0), length, Var(local=parameters[0])),
            )

        def accept() -> Computation:
            """Answer the scope's unit, accepting the derivation.

            Returns
            -------
            Computation
                ``()``.
            """
            return Return(value=LiteralValue(value=None, type=UNIT))

        def whole(found: Local) -> Computation:
            """Accept a goal item, requiring a span to cover the sentence.

            Parameters
            ----------
            found : Local
                The goal item.

            Returns
            -------
            Computation
                Acceptance, or an empty choice for a span over part of
                the sentence.
            """
            if not system.by_yield:
                return accept()
            return self.case(
                Var(local=found),
                UNIT,
                {
                    SPAN: lambda fields: If(
                        condition=self.primitive(
                            "and",
                            self.primitive("eq_int", Var(local=fields[0]), _int(0)),
                            self.primitive("eq_int", Var(local=fields[1]), length),
                        ),
                        then=accept(),
                        otherwise=self.fail(UNIT, "entry", "extent"),
                    )
                },
                accept,
                "entry",
                "extent",
            )

        goal_check = self.bind(
            "item",
            item,
            derived,
            lambda found: self.bind(
                "is_goal",
                BOOL,
                self.call(system.name("goal"), (Var(local=found),)),
                lambda is_goal: If(
                    condition=Var(local=is_goal),
                    then=whole(found),
                    otherwise=self.fail(UNIT, "entry", "goal"),
                ),
            ),
        )
        return Handle(
            instance=system.choice_cell[0].entry.instance,
            handler=search_handler.id,
            computation=Handle(
                instance=system.weight_cell[0].entry.instance,
                handler=collect_handler.id,
                computation=goal_check,
                static_arguments=(),
            ),
            static_arguments=(),
        )

    def inputs(self, signature: ComputationSignature) -> tuple[TypeExpr, ...]:
        """A computation's parameter types before any production table.

        Parameters
        ----------
        signature : ComputationSignature
            The computation's signature.

        Returns
        -------
        tuple[TypeExpr, ...]
            Its parameters, less the table the weighted variant appends.
        """
        if self.table is not None and signature.name in self.threaded.values():
            return signature.parameters[:-1]
        return signature.parameters

    def computation(
        self,
        signature: ComputationSignature,
        parameters: tuple[Local, ...],
        body: Computation,
    ) -> NamedComputation:
        """Wrap a generated body as a computation of its signature.

        The body is generated from a checked deduction, so it is not
        inferred here: the kernel recheck of the lowered module infers it
        once and refuses it if its type does not conform to the signature.

        Parameters
        ----------
        signature : ComputationSignature
            The registered signature.
        parameters : tuple[Local, ...]
            The parameter locals, in order.
        body : Computation
            The body.

        Returns
        -------
        NamedComputation
            The computation.

        """
        if self.table is not None and signature.name in self.threaded.values():
            parameters = (*parameters, self.table)
        return self.elaborator._declared_computation(
            signature,
            parameters,
            body,
            self.elaborator._origin(self.system.decl, self.path, "computation"),
        )


__all__ = []
