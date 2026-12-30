"""Top-level statement AST nodes for the quivers DSL.

Every Statement variant corresponds 1:1 to a top-level tree-sitter
production in ``grammars/qvr/grammar.js``. The `Statement`
tagged union discriminates via the ``kind`` field.

Sixteen Statement subclasses:

* `CompositionDecl`
* `CategoryDecl`
* `RuleDecl`
* `SchemaDecl`
* `ObjectDecl`
* `MorphismDecl`
* `BundleDecl`
* `ContractionDecl`
* `DefineDecl`
* `ExportDecl`
* `DeductionDecl`
* `SyntaxDecl`
* `EncoderDecl`
* `DecoderDecl`
* `LossDecl`
* `ProgramDecl`

Every declaration carries a ``docs: tuple[str, ...]`` field.
The ``option_block`` surface is modelled as
``options: dict[str, OptionValue]``; structured values use the
`OptionValue` tagged union.
"""

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import (
    CompositionLevel,
    OpenedName,
    Statement,
    OptionCall,
    OptionEntry,
    OptionFlag,
    OptionList,
    OptionName,
    OptionNumber,
    OptionString,
    OptionTuple,
    OptionValue,
)
from quivers.dsl.ast_nodes.deduction_parts import (
    DeductionStructure,
    DeductionCore,
    DeductionExtension,
    DeductionDataSlot,
    DeductionDataType,
    DeductionItemConstructor,
    DeductionSort,
    LexiconReference,
    RuleAssertion,
    RuleInstantiation,
    DeductionFormers,
    SortedAtom,
    SymbolOrigin,
)
from quivers.dsl.ast_nodes.expressions import Expr
from quivers.dsl.ast_nodes.lexical import (
    AtomFeatures,
    CategoryBinder,
    CategorySetDecl,
    LexicalRuleDecl,
    LexicalTemplate,
    SemanticsDecl,
    SpecializedWeight,
)
from quivers.dsl.ast_nodes.semirings import DeductionSemiring
from quivers.dsl.ast_nodes.qiec import (
    DerivingClass,
    QiecBinder,
    QiecComputation,
    QiecTypeExpr,
    QiecValueParameter,
)
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.program_steps import DrawArg, ProgramStep
from quivers.dsl.ast_nodes.structural import (
    ConstructorDecl,
    EquationDecl,
    EdgeKindDecl,
    EncoderInitRule,
    EncoderMessageRule,
    EncoderRule,
    EncoderUpdateRule,
    EncoderVarInit,
    SortDecl,
    SortDim,
    VertexKindDecl,
)
from quivers.dsl.ast_nodes.objects import ObjectExpr

# ---------------------------------------------------------------------------
# Statement root
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# composition
# ---------------------------------------------------------------------------


class CompositionRuleEntry(SettledModel):
    """One entry of a ``composition`` body block.

    Function-valued entries (``tensor_op``, ``join``, ``negation``,
    ``meet``) declare a lambda over named parameters; value-valued
    entries (``unit``, ``zero``) declare a numeric literal. The
    ``params`` tuple is empty for value-valued entries.
    """

    key: str
    params: tuple[str, ...] = ()
    body: LetExprNode
    line: int = 0
    col: int = 0


class CompositionDecl(Statement):
    """``composition NAME [level=LEVEL] [: body]`` declaration.

    ``level`` records which algebraic level the option block
    advertises; the optional body defines the rule's operations
    inline.
    """

    name: str
    level: CompositionLevel | None = None
    body: tuple[CompositionRuleEntry, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["composition_decl"] = "composition_decl"

    @property
    def registry_name(self) -> str:
        """The built-in name, without the prefix added by module flattening."""
        return self.name.rsplit(":", 1)[-1].lower()


# ---------------------------------------------------------------------------
# category
# ---------------------------------------------------------------------------


class CategoryDecl(Statement):
    """``category NAME, NAME, ...`` declaration."""

    names: tuple[str, ...]
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["category_decl"] = "category_decl"


# ---------------------------------------------------------------------------
# rule (top-level CCG/Lambek)
# ---------------------------------------------------------------------------


class RuleDecl(Statement):
    """``rule NAME[variables] : premises |- conclusion`` declaration.

    Premises and conclusion are `ObjectExpr` patterns drawn from
    the unified type-expression family.
    """

    name: str
    variables: tuple[str, ...]
    premises: tuple[ObjectExpr, ...]
    conclusion: ObjectExpr
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["rule_decl"] = "rule_decl"


# ---------------------------------------------------------------------------
# schema (pattern-polymorphic morphism schema)
# ---------------------------------------------------------------------------


class SchemaParameter(SettledModel):
    """One ``names : type`` group inside a schema's parameter list."""

    names: tuple[str, ...]
    type_expr: ObjectExpr
    line: int = 0
    col: int = 0


class SchemaDecl(Statement):
    """``schema NAME[parameters] : DOM -> COD`` declaration."""

    name: str
    parameters: tuple[SchemaParameter, ...]
    domain: ObjectExpr
    codomain: ObjectExpr
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["schema_decl"] = "schema_decl"


# ---------------------------------------------------------------------------
# type: collapses object / space / alias / type-alias
# ---------------------------------------------------------------------------


class TypeInitializer(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """Sum of ``type NAME : VALUE`` value shapes.

    The grammar's ``_object_value`` choice corresponds 1:1 to this
    union.
    """


class TypeAbstractAlphabet(TypeInitializer):
    """The abstract alphabet of a module checked against its signature."""

    uniquely_decodable: bool = False
    kind: Literal["type_abstract_alphabet"] = "type_abstract_alphabet"


class TypeEnumSet(TypeInitializer):
    """``type Atoms : {NP, S, VP}`` enum-set initializer."""

    elements: tuple[str, ...]
    line: int = 0
    col: int = 0
    kind: Literal["type_enum_set"] = "type_enum_set"


class TypeFreeResiduated(TypeInitializer):
    """``type Cat : FreeResiduated(Atoms, depth=4, ops=[/, \\])`` initializer."""

    generators: str
    depth: int = 1
    ops: tuple[str, ...] = ("slash",)
    line: int = 0
    col: int = 0
    kind: Literal["type_free_residuated"] = "type_free_residuated"


class TypeFreeMonoid(TypeInitializer):
    """``type Words : FreeMonoid(Atoms, max_length=N)`` initializer."""

    generators: str
    max_length: int
    line: int = 0
    col: int = 0
    kind: Literal["type_free_monoid"] = "type_free_monoid"


class TypeFromExpr(TypeInitializer):
    """``type X : <type-expression>`` for every non-special-form value.

    Covers integer cardinalities, identifiers, products, coproducts,
    slashes, effect-applies, and constructor calls (FinSet, Real,
    Simplex, ...).
    """

    expr: ObjectExpr
    kind: Literal["type_from_expr"] = "type_from_expr"


class TypeOfValues(TypeInitializer):
    """The values of a type no object expression writes.

    A flat program declares such an object for a type alias named in an
    object position, as ``family Table : Type = Real[Fin 2, Fin 3]`` in
    ``Table -> Table``. A source declaration names the alias instead, which
    is a `TypeFromExpr`.
    """

    type_expr: QiecTypeExpr
    kind: Literal["type_of_values"] = "type_of_values"


class ObjectOfType(ObjectExpr):
    """A type applied to static arguments, naming the object of its values.

    A program's or morphism's domain or codomain writes a type of the
    module at its arguments, ``program p : Scan[Region] -> Weights[Region, 3]``,
    where a type without arguments is written by its name alone.

    Parameters
    ----------
    type_expr
        The applied type.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"object_of_type"``.
    """

    type_expr: QiecTypeExpr
    line: int = 0
    col: int = 0
    kind: Literal["object_of_type"] = "object_of_type"


class ObjectDecl(Statement):
    """``object NAME, ... : VALUE`` declaration.

    Each name registers an independent object with the same VALUE.
    The VALUE's shape picks the
    discrete-vs-continuous and reference-vs-initializer distinction;
    the compiler reads `init` to decide what kind of object
    (FinSet, EnumSet, FreeResiduated, FreeMonoid, ContinuousSpace) to
    register in the env.
    """

    names: tuple[str, ...]
    init: TypeInitializer
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["object_decl"] = "object_decl"


# ---------------------------------------------------------------------------
# morphism: single keyword + ~ initializer
# ---------------------------------------------------------------------------

type MorphismRole = Literal[
    "parameter", "observed", "kernel", "embed", "discretize", "let", "function"
]
"""Role attribute on a morphism declaration.

``parameter`` (learnable point estimate), ``observed`` (fixed
structural input), ``kernel`` (parametric Markov kernel with a family
prior), ``embed`` (FinSet -> ContinuousSpace boundary),
``discretize`` (ContinuousSpace -> FinSet boundary), ``let``
(deterministic let-bound morphism), ``function`` (learned deterministic
map between continuous spaces). Optional; when the option block
carries no ``role``, the morphism is a kernel. Every other role is
explicit.
"""


class MorphismInitFamily(SettledModel):
    """``~ Family(args)`` distribution-family initializer."""

    family: str
    args: tuple[DrawArg, ...] = ()
    line: int = 0
    col: int = 0


class MorphismDecl(Statement):
    """``morphism NAME, ... : DOM -> COD [options] [~ init]``.

    Each name declares an independent morphism (fresh parameters)
    with the same signature, options, and initializer. The morphism's
    role travels in the option block; the compiler reads
    ``options["role"]`` (kernel when absent) to pick the runtime
    construction.

    Initializer (``~`` clause, optional):

    * ``init_family``: ``~ Family(args)`` family call (used for
      kernel priors, latent priors, distribution-driven init).
    * ``init_expr``: ``~ <expression>`` arbitrary morphism-expression
      (used for explicit values, composition pipelines, ``~ auto``
      named recipes).

    The two init slots are mutually exclusive; exactly zero or one
    is populated.
    """

    names: tuple[str, ...]
    domain: ObjectExpr
    codomain: ObjectExpr
    options: tuple[OptionEntry, ...] = ()
    init_family: MorphismInitFamily | None = None
    init_expr: Expr | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["morphism_decl"] = "morphism_decl"


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------


class BundleDecl(Statement):
    """``bundle NAME : [rule1, rule2, ...]`` first-class schema bundle.

    Binds NAME to a tuple of schema references; ``parser(rules=NAME)``
    and ``chart_fold(binary=NAME, ...)`` resolve the bundle by name
    and splice its members into the rule list.
    """

    name: str
    rules: tuple[str, ...]
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["bundle_decl"] = "bundle_decl"


# ---------------------------------------------------------------------------
# contraction
# ---------------------------------------------------------------------------


class ContractionInput(SettledModel):
    """One input wire of a `ContractionDecl` declaration."""

    name: str
    input_domain: ObjectExpr
    input_codomain: ObjectExpr
    line: int = 0
    col: int = 0


class ContractionDecl(Statement):
    """``contraction NAME(inputs) : DOM -> COD [options]``.

    The option block carries:

    * ``rule=<NAME>`` (required): names the composition rule whose
      ``join`` is the fold operation for contracted axes.
    * ``share=[ax1, ax2, ...]``: keep listed axes element-wise even
      when they appear in multiple inputs.
    * ``wiring="<einsum>"``: explicit escape hatch; verbatim
      einsum string.
    """

    name: str
    inputs: tuple[ContractionInput, ...]
    domain: ObjectExpr
    codomain: ObjectExpr
    options: tuple[OptionEntry, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["contraction_decl"] = "contraction_decl"


# ---------------------------------------------------------------------------
# define / export
# ---------------------------------------------------------------------------


class DefineDecl(Statement):
    """``define NAME = EXPR [where: nested-defines]`` value binding.

    Unlike a `MorphismDecl` with ``role=let``, this is a
    value-level binding: its RHS is an arbitrary morphism Expr, not a
    morphism signature with an init. The program-step ``let`` binds
    tensor arithmetic instead; the two forms never share a keyword.

    The ``where`` field is typed as ``tuple[Statement, ...]`` (the
    union root) because didactic does not yet accept self-referential
    forward refs in field annotations. The parser only ever writes
    `DefineDecl` instances into the tuple.
    """

    name: str
    expr: Expr
    where: tuple[Statement, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["define_decl"] = "define_decl"


class ExportDecl(Statement):
    """``export EXPR`` module-level export."""

    expr: Expr
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["export_decl"] = "export_decl"


# ---------------------------------------------------------------------------
# deduction
# ---------------------------------------------------------------------------


class DeductionView(SettledModel):
    """An operation through which a pattern matches a value of an abstract type.

    A deduction declared in the body of a functor can hold values of a
    type its module parameter's signature leaves abstract. The signature
    may state an operation from that type to a declared family, such as
    ``define view(a : Formula) : Shape[Formula]``; a rule pattern then
    matches a value of the abstract type by a constructor of that family,
    reading the value through the operation. The module system records,
    on each rule it walks in such a body, every operation of the
    parameter's signature from one of its abstract types to a declared
    family, with the flat names of the instance being walked. The views
    belong to the rule, since a deduction elsewhere may extend the
    signature that states it and write its own rules over the type's own
    constructors.

    Parameters
    ----------
    type : QiecTypeExpr
        The abstract type, as the instance names it.
    codomain : QiecTypeExpr
        The operation's result type, an application of a declared family.
    operation : str
        The flat name of the operation in the instance.
    member : str
        The operation's name in the signature, for diagnostics.
    """

    type: QiecTypeExpr
    codomain: QiecTypeExpr
    operation: str
    member: str


class RuleView(SettledModel):
    """A value a rule computes from the values it matched, and its pattern.

    A pattern ``K(...)`` written where a value of an abstract type is
    expected, with ``K`` a constructor of a view's codomain, stands for a
    hidden variable bound where the pattern occurs, whose value the view
    maps to a value matching ``K(...)``. Each distinct pattern of a rule
    is one such variable.

    An expression written in a conclusion, as ``total(I + J)`` or
    ``cat(I, J, label(X))`` with ``label`` a computation, stands for a
    hidden variable too, which holds the expression's value. Each distinct
    expression of a rule at one type is one such variable.

    Parameters
    ----------
    hidden : str
        The hidden variable, which no source can spell, so no condition
        of the rule reads it.
    arguments : tuple of str
        The variables whose values are read: the hidden variable for a
        pattern, and an expression's variables, in the order it writes
        them, for an expression.
    pattern : ObjectExpr
        The pattern the computed value matches: a value of the view's
        codomain, or the hidden variable alone for an expression.
    view : DeductionView or None
        The view of a pattern; None for an expression.
    codomain : str
        The key of the data type the view's codomain is described under;
        empty for an expression.
    expression : ObjectExpr or None
        The expression, as the conclusion writes it; None for a pattern.
    computation : str
        The flat name of the computation of the arguments, generated when
        the deduction is composed; empty before.
    """

    hidden: str
    arguments: tuple[str, ...]
    pattern: ObjectExpr
    view: DeductionView | None = None
    codomain: str = ""
    expression: ObjectExpr | None = None
    computation: str = ""


class SequentRule(SettledModel):
    """A named sequent inside a deduction block.

    ``rule NAME : premises |- conclusion [pragma]``. Premise and
    conclusion type-expressions may contain single-uppercase
    wildcards (``X``, ``Y``) that bind to actual category
    subexpressions when the rule fires.

    The trailing pragma carries optional rule-level options:

    * ``#[learnable]`` -- allocate one learnable log-weight per
      distinct binding tuple observed at run time. The bindings
      tuple is ``(rule_name, *sorted_binding_values)``. The
      conclusion weight becomes ``semiring_product(premise_weights,
      param[bindings])``.
    * ``#[weight = expr]`` -- the conclusion weight is
      ``semiring_product(premise_weights, expr)`` where ``expr`` is
      a let-expression evaluated in the rule's binding scope
      (wildcards bound by the match are in scope). Most general
      form; subsumes ``learnable``.
    * ``#[parent = rule_name]`` -- compose this rule's weight
      additively with the named parent rule's weight on the same
      bindings. Specialisation as a correction term.
    * ``#[shared = F(p, q)]`` -- the rule's weight is the learnable
      weight family ``F`` at the index ``(p, q)``: one log-weight per
      index, read by every rule that names the same family and index.

    ``parameters`` is the static telescope of a rule schema
    (``rule r[n : Nat, e : Dir] : ...``); a rule with parameters is a
    family of rules that a ``rules`` line instantiates.

    ``weight_source`` is set only on the rules lexicon expansion
    (`quivers.dsl.lexical`) specializes to a lazily instantiated entry:
    such a rule reads its source rule's learned weight on the source's
    own bindings.

    ``readable`` holds the views in scope where the rule is written, and
    ``views`` the patterns the rule reads through one, in the order they
    bind, and then the expressions its conclusion computes, recorded when
    its slots are typed.
    """

    name: str
    premises: tuple[ObjectExpr, ...]
    conclusion: ObjectExpr
    guard: LetExprNode | None = None
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0
    parameters: tuple[QiecBinder, ...] = ()
    weight_source: SpecializedWeight | None = None
    schema: str | None = None
    readable: tuple[DeductionView, ...] = ()
    views: tuple[RuleView, ...] = ()

    @property
    def patterns(self) -> tuple[ObjectExpr, ...]:
        """Every pattern of the rule, in the order they bind its variables.

        Returns
        -------
        tuple of ObjectExpr
            The premises, the patterns read through views, and the
            conclusion.
        """
        return (
            *self.premises,
            *(view.pattern for view in self.views),
            self.conclusion,
        )


class LexiconCategory(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """Category position in a lexicon entry. Three shapes:

    * `LexiconCategoryFixed` -- a known category, e.g. ``Det``.
    * `LexiconCategoryWildcard` -- the ``*`` wildcard. The
      compiler treats the entry's category as a latent random variable
      and learns a Categorical distribution over the deduction's full
      atom set; one learnable weight is allocated per atom.
    * `LexiconCategoryRestricted` -- a candidate set ``{A, B}``.
      Same as wildcard but the Categorical is restricted to the listed
      atoms; one learnable weight per listed atom.
    """


class LexiconCategoryFixed(LexiconCategory):
    """``"the" : Det = the``."""

    category: ObjectExpr
    kind: Literal["fixed"] = "fixed"


class LexiconCategoryWildcard(LexiconCategory):
    """``"bank" : * = bank``. Latent over the deduction's atom set."""

    kind: Literal["wildcard"] = "wildcard"


class LexiconCategoryRestricted(LexiconCategory):
    """``"saw" : {V, N} = saw``. Latent over the listed atoms only."""

    atoms: tuple[str, ...]
    kind: Literal["restricted"] = "restricted"


class LexiconCategoryPolymorphic(LexiconCategory):
    """``"and" : ∀ X in Conj. Fwd(Bwd(X, X), X) = coord[X]``.

    A category schema: one entry per assignment of members of the named
    category sets to the variables (`quivers.dsl.lexical`).
    """

    binders: tuple[CategoryBinder, ...]
    category: ObjectExpr
    kind: Literal["polymorphic"] = "polymorphic"


class LexiconEntry(SettledModel):
    """One lexicon-block entry: ``"word", ... : CAT = LF``.

    Each word maps to the same category and logical form. A typed entry
    with an ``entry`` name may omit the logical form. ``weights``
    names the learned weight families the entry's weight multiplies:
    a written entry names them with ``#[shared = F]``, and lexicon
    expansion gives every instance of a polymorphic entry its entry's
    family and an entry a lexical rule derives the rule's family.

    ``stands_for`` names, for an instance of a lazily instantiated entry
    in the deduction the agenda engine runs (an agenda plan), the
    placeholder atom whose item stands for it in the chart: such an entry
    is no axiom, and under ``normalize=lhs`` it is a production of its
    category, read by the rules specialized to the placeholder, while the
    placeholder's own entry is an axiom and no production.

    ``derived_by`` names, for an entry a lexical rule in chart mode derives
    from a lexical item, that rule: the agenda engine derives the entry's
    item from the lexical item by the rule, and reads the rule's conclusion
    back as an axiom occurrence of the entry.
    """

    words: tuple[str, ...]
    category: LexiconCategory
    lf: LetExprNode | None = None
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0
    weights: tuple[str, ...] = ()
    stands_for: str = ""
    derived_by: str = ""


class DeductionDecl(Statement):
    """``deduction NAME : DOM -> COD [options] : body``.

    Body is an indented block of ``atoms``, ``rule``, ``lexicon``
    entries. ``semiring`` is the header's semiring parameter
    (``[S = I]`` or ``[S : T]``), ``None`` for the log semiring. The
    option block carries ``start=...``, ``depth=...``, ``axioms=...``,
    ``signature=...``, ``encoder=...``. ``deriving`` holds the classes of
    the header's ``deriving (...)`` clause, derived for the deduction's
    generated item family.

    ``extends``, ``lexicons``, and ``instantiations`` are the
    signatures, lexicon modules, and schema instantiations the body
    names; composition (`quivers.dsl.deduction_composition`) replaces
    them by the rules, atoms, and entries they stand for and records
    each atom's declaration in ``origins``, each rule's in
    ``rule_origins``, the signatures extended in ``cores``, and the
    structural laws of each view extended in ``structure``.

    ``data`` describes the first-order data types the item constructors'
    slots hold, closed under field types, and ``data_slots`` lists every
    item slot, declared or implicit, that holds one; composition
    (`quivers.dsl.deduction_data.describe_data`) resolves both and spells
    each data constructor of a rule by its label.

    ``category_sets``, ``semantics``, ``templates``, ``lexical_rules``,
    ``features``, and ``refines`` are the body's ``categories``,
    ``semantics``, ``template``, ``lexical rule``, featured ``atoms``, and
    ``refines`` lines; lexicon expansion (`quivers.dsl.lexical`) turns a
    deduction that uses them into one that does not. ``opened`` holds the
    bare labels an ``open`` reads as imported constructors, of the
    deduction and, once composed, of every signature and view it takes.
    ``assertions`` holds the static assertions about its rules, its own and,
    once composed, those of every signature it takes.

    ``sorts`` holds its ``sorts`` block and ``sorted_atoms`` the atoms it
    declares with one; composition declares each sort as a family and
    records it, with those of every signature it takes, in
    ``declared_sorts``.
    """

    name: str
    domain: ObjectExpr
    codomain: ObjectExpr
    options: tuple[OptionEntry, ...] = ()
    atoms: tuple[str, ...] = ()
    item_constructors: tuple[DeductionItemConstructor, ...] = ()
    data: tuple[DeductionDataType, ...] = ()
    data_slots: tuple[DeductionDataSlot, ...] = ()
    binders: tuple[str, ...] = ()
    rules: tuple[SequentRule, ...] = ()
    lexicon: tuple[LexiconEntry, ...] = ()
    lexicon_from_file: str | None = None
    lexicon_from_file_options: tuple[OptionEntry, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    deriving: tuple[DerivingClass, ...] = ()
    extends: tuple[DeductionExtension, ...] = ()
    lexicons: tuple[LexiconReference, ...] = ()
    instantiations: tuple[RuleInstantiation, ...] = ()
    origins: tuple[SymbolOrigin, ...] = ()
    rule_origins: tuple[SymbolOrigin, ...] = ()
    cores: tuple[DeductionCore, ...] = ()
    structure: tuple[DeductionStructure, ...] = ()
    semiring: DeductionSemiring | None = None
    category_sets: tuple[CategorySetDecl, ...] = ()
    semantics: SemanticsDecl | None = None
    templates: tuple[LexicalTemplate, ...] = ()
    lexical_rules: tuple[LexicalRuleDecl, ...] = ()
    features: tuple[AtomFeatures, ...] = ()
    refines: str = ""
    opened: tuple[OpenedName, ...] = ()
    assertions: tuple[RuleAssertion, ...] = ()
    formers: tuple[DeductionFormers, ...] = ()
    sorts: tuple[SortDecl, ...] = ()
    sorted_atoms: tuple[SortedAtom, ...] = ()
    declared_sorts: tuple[DeductionSort, ...] = ()
    kind: Literal["deduction_decl"] = "deduction_decl"


# ---------------------------------------------------------------------------
# signature
# ---------------------------------------------------------------------------


class SyntaxDecl(Statement):
    """``syntax NAME[(params)] [extends A, B]``: a second-order binding signature.

    Its body declares sorts, constructors with per-argument binding
    arities, equations, and vertex and edge kinds. ``extends`` names the
    syntaxes it extends, and ``bases`` holds the declarations it extends,
    directly or through one another, each once and after its own; a
    composed module fills it
    (`quivers.dsl.syntax_extension.compose_syntaxes`).
    """

    name: str
    params: tuple[str, ...] = ()
    extends: tuple[str, ...] = ()
    sorts: tuple[SortDecl, ...] = ()
    constructors: tuple[ConstructorDecl, ...] = ()
    vertex_kinds: tuple[VertexKindDecl, ...] = ()
    edge_kinds: tuple[EdgeKindDecl, ...] = ()
    equations: tuple[EquationDecl, ...] = ()
    equation_options: tuple[OptionEntry, ...] = ()
    assume_terminating: bool = False
    bases: "tuple[SyntaxDecl, ...]" = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["syntax_decl"] = "syntax_decl"

    @property
    def parts(self) -> tuple["SyntaxDecl", ...]:
        """The declarations whose members the syntax has.

        Returns
        -------
        tuple of SyntaxDecl
            The declarations it extends, then itself.
        """
        return (*self.bases, self)


# ---------------------------------------------------------------------------
# encoder / decoder / loss
# ---------------------------------------------------------------------------


class EncoderDecl(Statement):
    """``encoder NAME : SIG[(sig_args)] [options] [: body]``.

    The option block carries ``factory=...`` (factory-backed form)
    plus any factory keyword arguments. Body entries are
    ``dim``, ``iterations``, ``readout``, per-op rules,
    init/message/update rules, var_init rules.
    """

    name: str
    signature: str
    sig_args: tuple[str, ...] = ()
    options: tuple[OptionEntry, ...] = ()
    dims: tuple[SortDim, ...] = ()
    iterations: int | None = None
    readout: LetExprNode | None = None
    op_rules: tuple[EncoderRule, ...] = ()
    init_rules: tuple[EncoderInitRule, ...] = ()
    message_rules: tuple[EncoderMessageRule, ...] = ()
    update_rules: tuple[EncoderUpdateRule, ...] = ()
    var_inits: tuple[EncoderVarInit, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["encoder_decl"] = "encoder_decl"


class DecoderDecl(Statement):
    """``decoder NAME : SIG[(sig_args)] [options] : body``."""

    name: str
    signature: str
    sig_args: tuple[str, ...] = ()
    options: tuple[OptionEntry, ...] = ()
    dims: tuple[SortDim, ...] = ()
    structure: LetExprNode | None = None
    structure_arg: str | None = None
    primitive: LetExprNode | None = None
    primitive_arg: str | None = None
    factor: LetExprNode | None = None
    factor_arg: str | None = None
    binder_select: LetExprNode | None = None
    binder_select_arg: str | None = None
    recursive_default: bool = True
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["decoder_decl"] = "decoder_decl"


class LossDecl(Statement):
    """``loss NAME [options] : body``.

    Option keys: ``weight=<expr>``, ``on=<attachment>``. The
    ``on`` value is an `OptionCall` of one of ``program(NAME)``,
    ``deduction(NAME)``, ``encoder(NAME)``, ``decoder(NAME)``,
    ``rule(RULE, DEDUCTION)``, ``chart(DEDUCTION)``, or an
    `OptionFlag` ``global``.
    """

    name: str
    options: tuple[OptionEntry, ...] = ()
    body: LetExprNode
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["loss_decl"] = "loss_decl"


# ---------------------------------------------------------------------------
# program
# ---------------------------------------------------------------------------


class ProgramParam(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """Program-specific specialization and scalar-application metadata.

    Parameters
    ----------
    name
        The parameter's name, which every kind of parameter has.
    """

    name: str


class ObjectParam(ProgramParam):
    """Static object parameter: ``G : FinSet`` / ``Space`` / ``Object``."""

    name: str
    universe: Literal["FinSet", "Space", "Object"]
    line: int = 0
    col: int = 0
    kind: Literal["object_param"] = "object_param"


class ScalarParam(ProgramParam):
    """Runtime scalar metadata for ``s : Real`` or ``s : Nat``.

    The checked runtime declaration is recorded in ``value_parameters``;
    this metadata also supports named scalar partial application.
    """

    name: str
    scalar_kind: Literal["Real", "Nat"]
    line: int = 0
    col: int = 0
    kind: Literal["scalar_param"] = "scalar_param"


class MorphismParam(ProgramParam):
    """Static morphism parameter: ``f : Mor[A, B]``."""

    name: str
    domain: ObjectExpr
    codomain: ObjectExpr
    line: int = 0
    col: int = 0
    kind: Literal["morphism_param"] = "morphism_param"


class ProgramDecl(Statement):
    """A program's static binders, runtime interface, and effectful body.

    ``binders`` holds the shared QIEC static telescope. ``type_params``
    records object/morphism specialization and scalar partial application.
    ``value_parameters`` declares checked runtime values; ``params`` names
    domain factors when their types are inferred from the domain instead.
    The body contains executable steps and a terminal return: the returned
    variables ``return_vars``, labelled by ``return_labels`` in the form
    ``return (a: x, b: y)``, or a returned value ``return_value`` that is
    not a name or a tuple of names, such as ``return 0``. A returned value
    is also the final step, a let of `RETURNED_VALUE`, which
    ``return_vars`` names. A final case or pattern binding instead binds
    that local to the checked ``return_computation``.
    """

    name: str
    params: tuple[str, ...] | None = None
    type_params: tuple[ProgramParam, ...] | None = None
    binders: tuple[QiecBinder, ...] = ()
    value_parameters: tuple[QiecValueParameter, ...] = ()
    domain: ObjectExpr
    codomain: ObjectExpr
    options: tuple[OptionEntry, ...] = ()
    draws: tuple[ProgramStep, ...] = ()
    return_vars: tuple[str, ...] = ()
    return_labels: tuple[str, ...] | None = None
    return_value: LetExprNode | None = None
    return_computation: QiecComputation | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["program_decl"] = "program_decl"


RETURNED_VALUE = "return$value"
"""The local a program's returned value is bound to, as ``return 0`` reads.

A program that returns a value that is not a name or a tuple of names
binds it with a final let to this name, which no source spells (``$`` is
no identifier character), and returns the name; every consumer then reads
one returned name, and the emitter writes the value back."""


__all__ = [
    "BundleDecl",
    "CategoryDecl",
    "CompositionDecl",
    "CompositionRuleEntry",
    "ContractionDecl",
    "ContractionInput",
    "DecoderDecl",
    "DeductionDecl",
    "EncoderDecl",
    "ExportDecl",
    "DefineDecl",
    "LexiconCategory",
    "LexiconCategoryFixed",
    "LexiconCategoryPolymorphic",
    "LexiconCategoryRestricted",
    "LexiconCategoryWildcard",
    "LexiconEntry",
    "LossDecl",
    "MorphismDecl",
    "MorphismInitFamily",
    "MorphismParam",
    "MorphismRole",
    "ObjectParam",
    "OptionCall",
    "OptionEntry",
    "OptionFlag",
    "OptionList",
    "OptionName",
    "OptionNumber",
    "OptionString",
    "OptionTuple",
    "OptionValue",
    "ProgramDecl",
    "ProgramParam",
    "RuleDecl",
    "ScalarParam",
    "SchemaDecl",
    "SchemaParameter",
    "SequentRule",
    "SyntaxDecl",
    "Statement",
    "ObjectDecl",
    "TypeEnumSet",
    "TypeFreeMonoid",
    "TypeFreeResiduated",
    "TypeFromExpr",
    "TypeInitializer",
]
