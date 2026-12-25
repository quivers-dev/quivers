"""Rule presentations: typed judgments, rules, and their derivations.

A rule presentation (`RulePresentation`) states a deduction system as
QIEC declarations. Each judgment is an indexed family, and a judgment
instance is an application of the family to index arguments. A rule is
a constructor of its conclusion's family whose fields are its premise
judgments in order, followed by the values it carries; its telescope
holds its typed schematic variables. An axiom slot is a constructor with
no premises, and each input axiom is an occurrence of a slot with its own
identity. Proofs are thus an inductive family, and the QIEC checker that
checks every other declaration checks the presentation: `declarations`
lowers it, and construction runs `validate_module` on the result.

For the presentation with input occurrences ``A_j`` the derivations of a
judgment ``j`` are the initial algebra of the polynomial functor

    (F_A X)_j = A_j + sum over rules r : (j_1, ..., j_n) -> j of
                X_{j_1} x ... x X_{j_n},

and a fold of a derivation by an interpretation is the unique map out of
it. That is a description of the semantics; nothing here materializes
every derivation except `ReferenceInterpretation`, which is an oracle
for small systems and not an executor.

`ItemTable` reuses a single item for equal ground arguments. A presentation
is checked at construction. Its indexes (rules by conclusion family, rules
by premise family and position, the family dependency graph and its
components) and resolved registry are cached on first use.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from fractions import Fraction
from math import prod
from functools import cached_property, lru_cache
from types import MappingProxyType
from typing import Literal, cast
from weakref import WeakKeyDictionary

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._ground_values import Ground, ground_text, text_ground
from quivers.qiec._models import QiecModel
from quivers.qiec._slot_normal_forms import SlotNormalForms, active_normalizer
from quivers.core.laws import (
    ClaimSubject,
    Law,
    LawClaim,
    Tested,
)
from quivers.qiec.contracts import (
    WORD_RAM_EXPECTED_HASHING,
    Acyclic,
    ComplexityBound,
    ComplexityClaim,
    ComplexityParameter,
    Phase,
    Unresolved,
    InterpretationId,
    LinearCyclic,
    MonotonePolynomial,
    OccurrenceId,
    ParameterId,
    PresentationId,
    Recursion,
)
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.evaluator import Evaluator
from quivers.qiec.identifiers import ComputationId, ConstructorId, FamilyId
from quivers.qiec.kinds import (
    IndexBinder,
    IndexSort,
    NatSort,
    Telescope,
    TextSort,
    UserIndexSort,
    validate_telescope,
)
from quivers.qiec.checking import CheckContext, KernelError, KernelRegistry, infer_value
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.structural_laws import (
    ITEM_ROOT,
    StructuralLaws,
    StructuralMatch,
    StructuralQuotient,
    item_pattern,
    quotient_of,
)
from quivers.qiec.terms import ConstructorValue, LiteralValue, Local, Value, Var
from quivers.structural.families import data_value_type
from quivers.structural.signature import Signature, Term
from quivers.qiec.types import (
    BOOL,
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    ShapeIndex,
    TypeApplication,
    render_static,
)
from quivers.qiec.names import member_name
from quivers.qiec import _ground_binding


type Binding = dict[str, Ground]
"""Values of the schematic variables of a rule."""

VIEW_IMAGES = 65_536
"""How many images a presentation's views keep, the last ones read."""


class RuleError(ValueError):
    """A rule presentation is ill-formed."""


# ---------------------------------------------------------------------------
# declarations


class JudgmentDecl(QiecModel):
    """A judgment form: a family indexed by its arguments.

    Parameters
    ----------
    id : FamilyId
        The family's identity.
    name : str
        Its name.
    indices : Telescope
        Its arguments, each an index binder.
    """

    id: FamilyId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    indices: Telescope = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require index binders that may be refined.

        Raises
        ------
        ValueError
            If the telescope is malformed, holds a binder that is not an
            index binder, or a binder is not refinable.
        """
        validate_telescope(self.indices)
        for binder in self.indices:
            if not isinstance(binder, IndexBinder):
                raise ValueError(f"judgment {self.name!r} takes index arguments only")
            if not binder.refinable:
                raise ValueError(
                    f"argument {binder.name!r} of judgment {self.name!r} must be "
                    "refinable: a rule's conclusion fixes it"
                )


class Judgment(QiecModel):
    """A judgment instance: a family applied to index arguments.

    Parameters
    ----------
    family : FamilyId
        The judgment form.
    arguments : tuple of IndexTerm
        One per index of the form; they may mention the schematic
        variables of the enclosing rule.
    """

    family: FamilyId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[IndexTerm, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class Premise(QiecModel):
    """One premise of a rule, in its position.

    The premise is derived in the context ``before + context + after``.
    In an ordered context the two sides differ: in the Lambek calculus a
    hypothesis on the right introduces ``A / B`` and one on the left
    introduces ``B \\ A``.

    Parameters
    ----------
    judgment : Judgment
        What the premise has to derive.
    before : tuple of Judgment
        Hypotheses the premise may use that are inserted at the left of
        the rule's context, outermost first.
    after : tuple of Judgment
        Hypotheses inserted at its right, outermost first.
    """

    judgment: Judgment = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    before: tuple[Judgment, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    after: tuple[Judgment, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def hypotheses(self) -> tuple[Judgment, ...]:
        """Every hypothesis of the premise, left block then right block.

        Returns
        -------
        tuple of Judgment
            ``before + after``.
        """
        return (*self.before, *self.after)


class SideCondition(QiecModel):
    """A checked QIEC computation a rule instance has to satisfy.

    Parameters
    ----------
    computation : ComputationId
        A pure computation of the presentation's conditions with no
        telescope that returns ``Bool``.
    arguments : tuple of str
        The rule's schematic variables or value fields passed to it, one
        per parameter. A natural-number variable is passed as an
        ``Int``. A captured source guard reads closed matched terms at
        the deduction's nominal item type. A plain ground condition can
        read a nullary constructor of a closed sort as a ``String``.
    """

    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[str, ...] = ()


class RuleScope(QiecModel):
    """A bound on the free variables of a rule variable's value.

    ``rule r[T : S[N]]`` declares ``T`` a variable of the rule whose
    value, a term of a sort with binders, has every free variable below
    the number ``N``, a variable a premise binds. In a sequent calculus
    whose items carry the number of parameters introduced so far, this is
    the eigenvariable condition: a witness of the left rule for a
    universal, or of the right rule for an existential, may mention only
    the parameters introduced before it.

    Parameters
    ----------
    variable : str
        The scoped variable, of a sort with variable constructors.
    bound : str
        The natural-number variable its free variables lie below.
    """

    variable: str
    bound: str


class RuleView(QiecModel):
    """A pattern a rule matches against a value it computes from matched ones.

    The computation is applied to the ground values of the arguments, and
    the rule has an instance only when the image matches the pattern, which
    binds the pattern's remaining variables. The computation is pure and
    total, so an instance is a function of the premises the rule matched,
    and it is never inverted: every argument is bound by a premise or by an
    earlier view.

    A rule computes a value for one of two reasons. A pattern written where
    a value of an abstract type is expected matches the image of that value
    under a view of its signature: the view reads the one value, which the
    rule gives no name. A conclusion written ``total(I + J)`` holds a value
    computed from ``I`` and ``J``: the view reads both, and its pattern is a
    variable for the result, which the rule gives no name.

    Parameters
    ----------
    arguments : tuple of str
        The rule variables whose values the computation reads, in its
        parameters' order.
    hidden : str
        The variable of the telescope that no source writes: the value read,
        or the result.
    pattern : IndexTerm
        The pattern the image matches. A variable of a natural-number sort
        matches no negative image, so the rule has no instance there.
    computation : ComputationId or None
        A computation of the presentation's conditions, with one parameter
        per argument, that captures the declarations it reads. None while a
        deduction is being declared, before its item family exists for the
        computation to capture; a presentation with such a view is checked
        and is never run, and no module admits a handler that carries one.
    """

    arguments: tuple[str, ...]
    hidden: str
    pattern: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    computation: ComputationId | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def described(self) -> str:
        """The view in a message, by what it reads.

        Returns
        -------
        str
            The arguments' names, quoted.
        """
        return ", ".join(map(repr, self.arguments)) or "no value"


class ComputedRuleWeight(QiecModel):
    """A rule weight supplied by a named checked computation.

    The presentation records the requirement. Checked source lowers each
    application to a call on the rule telescope's bound fields. An executor
    without that lowering cannot give the rule a numerical weight.

    Parameters
    ----------
    operation : str
        The name of the computation in the owning source module.
    """

    operation: str


class Rule(QiecModel):
    """An inference rule: a constructor of its conclusion's proof family.

    The premise order is part of the rule: an interpretation receives
    the values of the premises in this order, and no executor may
    permute them unless the interpretation declares that it may.

    Parameters
    ----------
    id : ConstructorId
        The rule's identity, which is its constructor's.
    name : str
        Its name.
    telescope : Telescope
        Its typed schematic variables.
    premises : tuple of Premise
        Its premises, in order.
    conclusion : Judgment
        Its conclusion.
    values : tuple of FieldDef
        Values the rule carries beside its premises, such as the label of
        a leaf; their types are value types.
    side_condition : SideCondition or None
        A checked computation each instance has to satisfy.
    weight : ParameterId, ComputedRuleWeight, or None
        The parameter or checked computation that weights each application,
        or ``None`` for the unit weight.
    scopes : tuple of RuleScope
        Bounds on the free variables of scoped variables; each instance
        satisfies every one.
    views : tuple of RuleView
        Patterns matched through computations of matched values, in the
        order they bind, after the premises and before the scopes and the
        side condition.
    """

    id: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    telescope: Telescope = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    premises: tuple[Premise, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    conclusion: Judgment = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    values: tuple[FieldDef, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    side_condition: SideCondition | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    weight: ParameterId | ComputedRuleWeight | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    scopes: tuple[RuleScope, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    views: tuple[RuleView, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def arity(self) -> int:
        """The number of premises.

        Returns
        -------
        int
            The arity.
        """
        return len(self.premises)

    @property
    def written(self) -> Telescope:
        """The telescope without the variables no source writes.

        A rule gives no name to a value it reads through a view and none to
        a value it computes for its conclusion (`RuleView.hidden`), so no
        condition and no weight of the rule takes one as an argument.

        Returns
        -------
        Telescope
            The binders of the variables the rule writes, in order.
        """
        hidden = {view.hidden for view in self.views}
        return tuple(binder for binder in self.telescope if binder.name not in hidden)


class AxiomSlot(QiecModel):
    """A kind of input axiom: a rule with no premises filled at run time.

    Each input is an `AxiomOccurrence` of a slot with its own identity, so
    two equal inputs are two axioms.

    Parameters
    ----------
    id : ConstructorId
        The slot's identity, which is its constructor's.
    name : str
        Its name.
    telescope : Telescope
        Its schematic variables.
    judgment : Judgment
        The judgment an occurrence derives.
    values : tuple of FieldDef
        Values an occurrence carries.
    weight : ParameterId or None
        The parameter that weights every occurrence, or ``None`` when each
        occurrence brings its own weight.
    """

    id: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    telescope: Telescope = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    judgment: Judgment = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    values: tuple[FieldDef, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    weight: ParameterId | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )


# ---------------------------------------------------------------------------
# items


class Item(QiecModel):
    """A ground judgment instance: a family with ground arguments.

    An item is a conclusion, not a proof: one item may have many
    derivations. `ItemTable` interns items so that equal items are one
    object.

    Parameters
    ----------
    family : FamilyId
        The judgment form.
    arguments : tuple of Ground
        Its ground arguments.
    """

    family: FamilyId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[Ground, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class ItemTable:
    """Intern equal ground arguments as one item.

    Each lookup hashes the supplied ground arguments and may compare them
    structurally. The returned item compares to itself by identity and saves
    its own hash on first hashing.

    Parameters
    ----------
    quotient : StructuralQuotient or None
        The structural laws items are taken modulo, whose canonical forms
        are interned; None for items compared as built.
    presentation : RulePresentation or None
        The presentation whose normalized item slots replace each term by
        its normal form before it is interned
        (`RulePresentation.normal_arguments`); None when every slot reads
        its terms as built.
    """

    def __init__(
        self,
        quotient: StructuralQuotient | None = None,
        presentation: RulePresentation | None = None,
    ) -> None:
        self._items: dict[tuple[FamilyId, tuple[Ground, ...]], Item] = {}
        self.quotient = quotient
        self.presentation = (
            presentation
            if presentation is not None and presentation.normal_forms
            else None
        )

    def intern(self, family: FamilyId, arguments: tuple[Ground, ...]) -> Item:
        """The one item of a family with these arguments.

        Parameters
        ----------
        family : FamilyId
            The judgment form.
        arguments : tuple of Ground
            The ground arguments; under structural laws, any member of
            their class, and in a normalized slot, any term with the
            slot's normal form.

        Returns
        -------
        Item
            The same object for equal family and arguments, or under
            structural laws for equal family and classes of arguments.
        """
        if self.presentation is not None:
            arguments = self.presentation.normal_arguments(family, arguments)
        if self.quotient is not None:
            arguments = canonical_arguments(self.quotient, arguments)
        key = (family, arguments)
        item = self._items.get(key)
        if item is None:
            item = Item(family=family, arguments=arguments)
            self._items[key] = item
        return item

    def __len__(self) -> int:
        """The number of distinct items.

        Returns
        -------
        int
            The count.
        """
        return len(self._items)


class AxiomOccurrence(QiecModel):
    """One input axiom: an occurrence of a slot at ground arguments.

    Parameters
    ----------
    slot : ConstructorId
        The slot.
    occurrence : OccurrenceId
        The identity of this occurrence.
    binding : tuple of tuple of str and Ground
        Values of the slot's schematic variables, by name.
    values : tuple of str or int or float or bool
        Values of the slot's value fields, in order.
    """

    slot: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    occurrence: OccurrenceId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    binding: tuple[tuple[str, Ground], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    values: tuple[str | int | float | bool, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class Hole(QiecModel):
    """An open hypothesis in a derivation: a variable of its context.

    Parameters
    ----------
    index : int
        Its de Bruijn index in the context where it occurs: 0 is the
        innermost hypothesis.
    item : Item
        The item it assumes.
    tag : str
        Always ``"hole"``.
    """

    index: int
    item: Item = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["hole"] = "hole"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require a nonnegative index.

        Raises
        ------
        ValueError
            If it is negative.
        """
        if self.index < 0:
            raise ValueError("a hole's index is at least zero")


class Derivation(QiecModel):
    """A derivation tree: a proof of an item, not the item.

    Parameters
    ----------
    constructor : ConstructorId
        The rule or axiom slot at the root.
    item : Item
        The item it proves.
    binding : tuple of tuple of str and Ground
        Values of the rule's schematic variables.
    values : tuple of str or int or float or bool
        Values of the rule's value fields.
    occurrence : OccurrenceId or None
        The input occurrence, for an axiom.
    premises : tuple of Derivation or Hole
        Derivations of the premises, in order; a hole is an open
        hypothesis.
    """

    constructor: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    item: Item = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    binding: tuple[tuple[str, Ground], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    values: tuple[str | int | float | bool, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    occurrence: OccurrenceId | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    premises: tuple[Derivation | Hole, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def size(self) -> int:
        """The number of nodes, holes included.

        Returns
        -------
        int
            The nodes of the tree, counted without recursion.
        """
        count = 0
        stack: list[Derivation | Hole] = [self]
        while stack:
            node = stack.pop()
            count += 1
            if isinstance(node, Derivation):
                stack.extend(node.premises)
        return count


type ProofNode = Derivation | Hole
"""A derivation or an open hypothesis."""


# ---------------------------------------------------------------------------
# matching


class MatchError(RuleError):
    """A pattern cannot be matched or evaluated with the variables bound."""


class UndefinedInstance(MatchError):
    """An instantiation's body names a parameter other than as its variable.

    A parameter of an instantiation is a variable of the sort its variable
    constructor builds. A body that names it as a variable of another sort,
    or at a reference field
    (`quivers.qiec.kinds.UserIndexSort.reference_fields`), is ill-sorted
    there: no term of the parameter's sort can stand at that occurrence.
    The rule then has no instance at that binding: matching fails, and
    `instances_defined` refuses the binding before a conclusion is built.
    """


def ground_literal(term: IndexLiteral) -> Ground:
    """The ground value of a literal.

    Parameters
    ----------
    term : IndexLiteral
        The literal.

    Returns
    -------
    Ground
        Its value: the number, the constructor's label, or the string as a
        `text_ground` value.
    """
    if isinstance(term.sort, TextSort):
        assert isinstance(term.value, str)
        return text_ground(term.value)
    return term.value


def scope_width(rule: Rule, scope: RuleScope) -> int:
    """The number of variables a scoped variable abstracts.

    A scoped variable written as a term is scoped as that term; one
    written as the body of a scope, ``x. M[x]`` or ``M[T]``, is scoped as
    the abstraction, so its value's free variables lie below the bound
    plus the variables the body abstracts, the variables of every sort
    sharing one index space.

    Parameters
    ----------
    rule : Rule
        The rule.
    scope : RuleScope
        One of its scopes.

    Returns
    -------
    int
        The number of values every instantiation of the variable takes,
        zero when the rule writes it only as a term.

    Raises
    ------
    RuleError
        If the rule writes the variable both as a term and as a body, or
        instantiates it at different numbers of values.
    """
    widths: set[int] = set()

    def visit(node: IndexTerm, depth: int) -> None:
        """Record the number of values at each occurrence of the variable.

        Parameters
        ----------
        node : IndexTerm
            A term of the rule.
        depth : int
            The binders of the item around it; a variable written bare
            under them is the body of their scope at their variables.
        """
        if isinstance(node, IndexVariable) and node.name == scope.variable:
            widths.add(depth)
        elif isinstance(node, IndexInstantiation):
            if (
                isinstance(node.body, IndexVariable)
                and node.body.name == scope.variable
            ):
                widths.add(len(node.values))
            else:
                visit(node.body, 0)
            for value in node.values:
                visit(value, depth)
        elif isinstance(node, IndexConstructor):
            counts = (
                node.sort.binds(node.name)
                if isinstance(node.sort, UserIndexSort)
                else (0,) * len(node.arguments)
            )
            for part, count in zip(node.arguments, counts, strict=True):
                visit(part, depth + count)
        elif isinstance(node, IndexSum):
            for part in node.terms:
                visit(part, depth)
        elif isinstance(node, IndexProduct):
            for part in node.factors:
                visit(part, depth)

    for judgment in (
        rule.conclusion,
        *(premise.judgment for premise in rule.premises),
    ):
        for argument in judgment.arguments:
            visit(argument, 0)
    for view in rule.views:
        visit(view.pattern, 0)
    if len(widths) > 1:
        raise RuleError(
            f"{rule.name!r} scopes {scope.variable!r}, which it writes with "
            f"{' and '.join(str(width) for width in sorted(widths))} values; a "
            "scope bounds a term or the abstraction of a body, so every "
            "occurrence takes the same number of values"
        )
    return next(iter(widths), 0)


def scope_sort(rule: Rule, scope: RuleScope) -> UserIndexSort:
    """The sort of a scoped variable, whose binders count its free variables.

    Parameters
    ----------
    rule : Rule
        The rule.
    scope : RuleScope
        One of its scopes.

    Returns
    -------
    UserIndexSort
        The sort of the scoped variable's telescope binder.

    Raises
    ------
    RuleError
        If the telescope does not bind the variable at a sort with
        variable constructors, or does not bind the bound at a number.
    """
    binders = {binder.name: binder for binder in rule.telescope}
    variable = binders.get(scope.variable)
    if not (
        isinstance(variable, IndexBinder)
        and isinstance(variable.sort, UserIndexSort)
        and variable.sort.variable_constructors
    ):
        raise RuleError(
            f"{rule.name!r} scopes {scope.variable!r}, which its telescope does "
            "not bind at a sort with variables"
        )
    bound = binders.get(scope.bound)
    if not (isinstance(bound, IndexBinder) and isinstance(bound.sort, NatSort)):
        raise RuleError(
            f"{rule.name!r} scopes {scope.variable!r} below {scope.bound!r}, which "
            "its telescope does not bind at a number"
        )
    return variable.sort


def scopes_hold(rule: Rule, binding: Mapping[str, Ground]) -> bool:
    """Whether an instance satisfies every scope of its rule.

    Parameters
    ----------
    rule : Rule
        The rule.
    binding : Mapping of str to Ground
        Ground values of its variables, including every scoped variable
        and every bound.

    Returns
    -------
    bool
        True when each scoped variable's value has every free variable
        below its bound.

    Raises
    ------
    MatchError
        If the binding lacks a scoped variable or a bound.
    """
    for scope in rule.scopes:
        if scope.variable not in binding or scope.bound not in binding:
            raise MatchError(
                f"the scope of {scope.variable!r} in {rule.name!r} reads a variable "
                "the instance does not bind"
            )
        bound = binding[scope.bound]
        assert isinstance(bound, int)
        free = _ground_binding.free_variables(
            binding[scope.variable], scope_sort(rule, scope)
        )
        if any(index >= bound + scope_width(rule, scope) for index in free):
            return False
    return True


def _instantiations(term: IndexTerm) -> Iterator[IndexInstantiation]:
    """The instantiations in an index term, outermost first.

    Parameters
    ----------
    term : IndexTerm
        The term.

    Yields
    ------
    IndexInstantiation
        Each instantiation, then those in its body and values.
    """
    pending = [term]
    while pending:
        node = pending.pop()
        if isinstance(node, IndexInstantiation):
            yield node
            pending.extend((node.body, *node.values))
        elif isinstance(node, IndexConstructor):
            pending.extend(node.arguments)
        elif isinstance(node, IndexSum):
            pending.extend(node.terms)


def instances_defined(rule: Rule, binding: Mapping[str, Ground]) -> bool:
    """Whether every instantiation a rule's conclusion computes is defined.

    Parameters
    ----------
    rule : Rule
        The rule.
    binding : Mapping of str to Ground
        Ground values of its variables; an engine that checks a guard on
        the variables the guard reads alone leaves the instantiations over
        others to the engine's own computation of the conclusion.

    Returns
    -------
    bool
        False when an instantiation of the conclusion over bound variables
        has a body that names a parameter other than as a variable of its
        sort (`UndefinedInstance`), so the rule has no instance at the
        binding.
    """
    for argument in rule.conclusion.arguments:
        for term in _instantiations(argument):
            if any(variable.name not in binding for variable in _variables(term)):
                continue
            try:
                evaluate_index(term, binding)
            except UndefinedInstance:
                return False
    return True


def evaluate_index(term: IndexTerm, binding: Mapping[str, Ground]) -> Ground:
    """The ground value of an index term whose variables are bound.

    Parameters
    ----------
    term : IndexTerm
        The term.
    binding : Mapping[str, Ground]
        Values of its variables.

    Returns
    -------
    Ground
        Its value.

    Raises
    ------
    UndefinedInstance
        If an instantiation's body names a parameter other than as a
        variable of its sort.
    MatchError
        If a variable is unbound, a sum has a summand that is not a
        number, or the term is a shape.
    """
    if isinstance(term, IndexVariable):
        if term.name not in binding:
            raise MatchError(f"index variable {term.name!r} is unbound")
        return binding[term.name]
    if isinstance(term, IndexLiteral):
        return ground_literal(term)
    if isinstance(term, IndexConstructor):
        return (term.name, *(evaluate_index(item, binding) for item in term.arguments))
    if isinstance(term, IndexInstantiation):
        instance = _ground_binding.instantiate(
            evaluate_index(term.body, binding),
            tuple(evaluate_index(value, binding) for value in term.values),
            term.parameters,
            term.depth,
            term.sort,
        )
        if instance is None:
            raise UndefinedInstance(
                f"{render_static(term)} instantiates a body that names a parameter "
                "other than as a variable of its sort"
            )
        return instance
    if isinstance(term, IndexSum | IndexProduct):
        parts = term.terms if isinstance(term, IndexSum) else term.factors
        values = []
        for part in parts:
            value = evaluate_index(part, binding)
            if not isinstance(value, int):
                raise MatchError(f"{render_static(part)} is not a number")
            values.append(value)
        if isinstance(term, IndexSum):
            return term.constant + sum(values)
        return prod(values)
    raise MatchError("a shape is not a judgment argument")


def canonical_arguments(
    quotient: StructuralQuotient, arguments: tuple[Ground, ...]
) -> tuple[Ground, ...]:
    """The canonical members of the classes of a judgment's arguments.

    Parameters
    ----------
    quotient : StructuralQuotient
        The structural laws.
    arguments : tuple of Ground
        The arguments.

    Returns
    -------
    tuple of Ground
        One canonical member per argument.
    """
    root = quotient.canonical((ITEM_ROOT, *arguments))
    assert isinstance(root, tuple)
    return cast(tuple[Ground, ...], root[1:])


def judgment_matches(
    quotient: StructuralQuotient | None,
    pattern: Judgment,
    item: Item,
    binding: Mapping[str, Ground] | None = None,
    *,
    premise: bool,
) -> list[tuple[Binding, StructuralMatch | None]]:
    """Every match of a judgment pattern against an item.

    Without structural laws an item matches a pattern at most once. Under
    them it matches once per distinct match against the classes of its
    arguments (`StructuralQuotient.members`), each binding its variables
    to canonical members, and two matches with equal bindings are kept
    apart.

    Parameters
    ----------
    quotient : StructuralQuotient or None
        The structural laws, if any.
    pattern : Judgment
        The pattern.
    item : Item
        The item.
    binding : Mapping[str, Ground] or None
        Variables already bound; each match must agree with them.
    premise : bool
        Whether the pattern is a premise, whose abstractions match by
        abstraction (`match_index`), rather than a conclusion, whose
        instantiations are built by substitution.

    Returns
    -------
    list of tuple of Binding and StructuralMatch or None
        Each extended binding with its structural match, which is
        ``None`` without laws.
    """
    if pattern.family != item.family:
        return []
    if quotient is None:
        extended = dict(binding or {})
        if all(
            match_index(term, value, extended, premise=premise)
            for term, value in zip(pattern.arguments, item.arguments, strict=True)
        ):
            return [(extended, None)]
        return []
    found: list[tuple[Binding, StructuralMatch | None]] = []
    for match in quotient.members(
        item_pattern(pattern.arguments), (ITEM_ROOT, *item.arguments)
    ):
        member = match.member
        assert isinstance(member, tuple)
        extended = dict(binding or {})
        if all(
            match_index(term, value, extended, premise=premise)
            for term, value in zip(
                pattern.arguments, cast(tuple[Ground, ...], member[1:]), strict=True
            )
        ):
            found.append((extended, match))
    return found


type Pending = tuple[tuple[IndexTerm, Ground, bool], ...]
"""Instantiations a match left to check, each with the value it must equal
and whether it occurs in a premise."""


def _abstraction_at(term: IndexInstantiation, premise: bool) -> bool:
    """Whether an occurrence of an instantiation is matched by abstraction.

    In a premise every abstraction is (`abstraction_indices`). In a
    conclusion, whose instantiations are built by substitution, only one
    at distinct numerals below its depth is, a pattern in the sense of
    Miller, for which abstraction inverts substitution.

    Parameters
    ----------
    term : IndexInstantiation
        The instantiation.
    premise : bool
        Whether it occurs in a premise.

    Returns
    -------
    bool
        Whether matching it abstracts the value.
    """
    if premise:
        return abstraction_indices(term) is not None
    parameters = miller_parameters(term)
    return parameters is not None and all(
        parameter < term.depth for parameter in parameters
    )


def _deferrable(term: IndexTerm, binding: Binding, premise: bool) -> bool:
    """Whether matching must wait for an instantiation's variables.

    Parameters
    ----------
    term : IndexTerm
        A subterm of a pattern.
    binding : Binding
        The variables bound so far.
    premise : bool
        Whether the pattern is a premise.

    Returns
    -------
    bool
        ``True`` for an instantiation whose variables only another
        position binds: an abstraction whose variables' indices are
        unbound, or any other instantiation with an unbound variable,
        which substitution computes from its variables.
    """
    if not isinstance(term, IndexInstantiation):
        return False
    if _abstraction_at(term, premise):
        indices = abstraction_indices(term)
        assert indices is not None
        return any(
            variable.name not in binding
            for index in indices
            for variable in _variables(index)
        )
    return any(variable.name not in binding for variable in _variables(term))


def _match_deferring(
    term: IndexTerm,
    value: Ground,
    binding: Binding,
    pending: list[tuple[IndexTerm, Ground, bool]],
    premise: bool,
) -> bool:
    """Match a term, setting aside the instantiations its variables do not fix yet.

    Parameters
    ----------
    term : IndexTerm
        The pattern.
    value : Ground
        The ground value.
    binding : Binding
        The variables bound so far; extended in place.
    pending : list of tuple of IndexTerm, Ground and bool
        The instantiations set aside, extended in place.
    premise : bool
        Whether the pattern is a premise.

    Returns
    -------
    bool
        Whether the match may succeed once the pending checks hold.
    """
    if _deferrable(term, binding, premise):
        pending.append((term, value, premise))
        return True
    if isinstance(term, IndexConstructor):
        if not isinstance(value, tuple) or len(value) != len(term.arguments) + 1:
            return False
        if value[0] != term.name:
            return False
        return all(
            _match_deferring(item, part, binding, pending, premise)
            for item, part in zip(term.arguments, value[1:], strict=True)
        )
    return match_index(term, value, binding, premise=premise)


def settle_pending(pending: Pending, binding: Binding) -> Pending | None:
    """Check or solve the set-aside instantiations whose variables are now bound.

    An abstraction whose indices are bound binds its body, which may make
    another instantiation ready, so the checks run until none is.

    Parameters
    ----------
    pending : Pending
        The instantiations set aside, with their values.
    binding : Binding
        The variables bound so far; extended in place by the bodies the
        abstractions bind.

    Returns
    -------
    Pending or None
        The checks still waiting for variables, or ``None`` when one
        fails.

    """
    waiting = list(pending)
    progressed = True
    while progressed:
        progressed = False
        left: list[tuple[IndexTerm, Ground, bool]] = []
        for term, value, premise in waiting:
            if _deferrable(term, binding, premise):
                left.append((term, value, premise))
                continue
            progressed = True
            if not match_index(term, value, binding, premise=premise):
                return None
        waiting = left
    return tuple(waiting)


def deferred_judgment_matches(
    quotient: StructuralQuotient | None,
    pattern: Judgment,
    item: Item,
    binding: Binding | None = None,
    *,
    premise: bool,
) -> list[tuple[Binding, StructuralMatch | None, Pending]]:
    """Every match of a judgment, with the instantiations it cannot check yet.

    A premise matched before the premises that bind the variables of one
    of its instantiations, as a join triggered by a new item matches it,
    sets the instantiation aside; the caller checks it with `settle_pending` once
    the instance is complete.

    Parameters
    ----------
    quotient : StructuralQuotient or None
        The structural laws, if any.
    pattern : Judgment
        The pattern.
    item : Item
        The item.
    binding : Binding or None
        Variables already bound; each match must agree with them.
    premise : bool
        Whether the pattern is a premise (`judgment_matches`).

    Returns
    -------
    list of tuple of Binding, StructuralMatch or None, and Pending
        Each extended binding with its structural match and the checks
        it left.
    """
    if pattern.family != item.family:
        return []
    members: list[tuple[tuple[Ground, ...], StructuralMatch | None]]
    if quotient is None:
        members = [(item.arguments, None)]
    else:
        members = []
        for match in quotient.members(
            item_pattern(pattern.arguments), (ITEM_ROOT, *item.arguments)
        ):
            member = match.member
            assert isinstance(member, tuple)
            members.append((cast(tuple[Ground, ...], member[1:]), match))
    found: list[tuple[Binding, StructuralMatch | None, Pending]] = []
    for arguments, match in members:
        extended = dict(binding or {})
        pending: list[tuple[IndexTerm, Ground, bool]] = []
        if not all(
            _match_deferring(term, value, extended, pending, premise)
            for term, value in zip(pattern.arguments, arguments, strict=True)
        ):
            continue
        left = settle_pending(tuple(pending), extended)
        if left is not None:
            found.append((extended, match, left))
    return found


def admits_image(pattern: IndexTerm, image: Ground) -> bool:
    """Whether a view's pattern can stand for an image of its sort.

    An integer and a natural number are one ground number, and a view may
    compute a negative one, as a difference does. A variable of the
    natural-number sort stands for no such value.

    Parameters
    ----------
    pattern : IndexTerm
        The view's pattern.
    image : Ground
        The value its computation gave.

    Returns
    -------
    bool
        False only for a negative number at a variable of that sort.
    """
    return not (
        isinstance(pattern, IndexVariable)
        and isinstance(pattern.sort, NatSort)
        and isinstance(image, int)
        and image < 0
    )


def match_image(pattern: IndexTerm, image: Ground, binding: Binding) -> bool:
    """Extend a binding so that a view's pattern equals its image.

    Parameters
    ----------
    pattern : IndexTerm
        The view's pattern.
    image : Ground
        The value its computation gave.
    binding : Binding
        The variables bound so far; extended in place on success.

    Returns
    -------
    bool
        Whether the pattern admits the image (`admits_image`) and an
        extension exists. On failure the binding may hold variables bound
        by this call.
    """
    return admits_image(pattern, image) and match_index(
        pattern, image, binding, premise=True
    )


def match_index(
    term: IndexTerm, value: Ground, binding: Binding, *, premise: bool
) -> bool:
    """Extend a binding so that an index term equals a ground value.

    The work includes the pattern and any structural comparisons with
    previously bound ground values. In a premise, an abstraction
    ``A[v(t_1), ..., v(t_n)]`` (`abstraction_indices`) matches a value
    when ``A`` is the value with every free occurrence of the named
    variables made its parameters: it binds ``A`` to that body, or, when
    ``A`` is bound, requires it to be that body. ``A`` thus has no free
    occurrence of the variables, the eigenvariable condition of the
    generalization rule (Gentzen 1935). A conclusion's
    instantiations are built by substitution, so matching one compares the
    value with the substitution, except at distinct variables bound around
    it, where abstraction is its inverse (Miller 1991).

    Parameters
    ----------
    term : IndexTerm
        The pattern.
    value : Ground
        The ground value.
    binding : Binding
        The variables bound so far; extended in place on success.
    premise : bool
        Whether the pattern is a premise.

    Returns
    -------
    bool
        Whether an extension exists. On failure the binding may hold
        variables bound by this call.

    Raises
    ------
    MatchError
        If a sum has more than one unbound variable, an instantiation that
        is no abstraction has an unbound variable, or an abstraction's
        indices are unbound, which the presentation's validation excludes
        for premises matched in order (`deferred_judgment_matches` matches
        out of order).
    """
    if isinstance(term, IndexVariable):
        if term.name in binding:
            return binding[term.name] == value
        binding[term.name] = value
        return True
    if isinstance(term, IndexLiteral):
        return ground_literal(term) == value
    if isinstance(term, IndexConstructor):
        if not isinstance(value, tuple) or len(value) != len(term.arguments) + 1:
            return False
        if value[0] != term.name:
            return False
        return all(
            match_index(item, part, binding, premise=premise)
            for item, part in zip(term.arguments, value[1:], strict=True)
        )
    if isinstance(term, IndexInstantiation):
        if _abstraction_at(term, premise):
            assert isinstance(term.body, IndexVariable)
            parameters = abstraction_parameters(term, binding)
            if parameters is None:
                raise MatchError(
                    "an abstraction at variables whose indices nothing bound "
                    "before it is matched once they are bound"
                )
            body = abstraction_body(term, value, parameters)
            if body is None:
                return False
            if term.body.name not in binding:
                binding[term.body.name] = body
                return True
            return binding[term.body.name] == body
        if any(variable.name not in binding for variable in _variables(term)):
            raise MatchError(
                "an instantiation at terms nothing bound before it is not a "
                "pattern, so it is matched once its variables are bound"
            )
        try:
            return evaluate_index(term, binding) == value
        except UndefinedInstance:
            return False
    if isinstance(term, IndexProduct):
        if any(item.name not in binding for item in term.factors):
            raise MatchError("a product with an unbound factor is not a pattern")
        return evaluate_index(term, binding) == value
    if isinstance(term, IndexSum):
        if not isinstance(value, int):
            return False
        unbound = [
            item
            for item in term.terms
            if any(variable.name not in binding for variable in _variables(item))
        ]
        known = term.constant
        for item in term.terms:
            if item in unbound:
                continue
            bound = evaluate_index(item, binding)
            if not isinstance(bound, int):
                return False
            known += bound
        if not unbound:
            return known == value
        if len(unbound) > 1 or not isinstance(unbound[0], IndexVariable):
            raise MatchError(
                "an index sum with two unbound summands, or an unbound "
                "product, is not a pattern"
            )
        rest = value - known
        if rest < 0:
            return False
        binding[unbound[0].name] = rest
        return True
    if isinstance(term, ShapeIndex):
        raise MatchError("a shape is not a judgment argument")
    raise MatchError("unknown index term")


def _index_nodes(term: IndexTerm) -> Iterator[IndexTerm]:
    """Visit index term occurrences in left-to-right preorder.

    Parameters
    ----------
    term : IndexTerm
        The root of the walk. Shapes are opaque to judgment matching.

    Yields
    ------
    IndexTerm
        Every occurrence, including variables inside an index sum.
    """
    pending = [term]
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, IndexConstructor):
            pending.extend(reversed(node.arguments))
        elif isinstance(node, IndexInstantiation):
            pending.extend(reversed((node.body, *node.values)))
        elif isinstance(node, IndexSum):
            pending.extend(reversed(node.terms))
        elif isinstance(node, IndexProduct):
            pending.extend(reversed(node.factors))


def _variables(term: IndexTerm) -> Iterator[IndexVariable]:
    """The variables of an index term, with repeats.

    Parameters
    ----------
    term : IndexTerm
        The term.

    Yields
    ------
    IndexVariable
        Each variable occurrence.
    """
    for node in _index_nodes(term):
        if isinstance(node, IndexVariable):
            yield node


def _constructors(term: IndexTerm) -> Iterator[IndexConstructor]:
    """The constructor applications in an index term.

    Parameters
    ----------
    term : IndexTerm
        The term.

    Yields
    ------
    IndexConstructor
        Each application, outermost first.
    """
    for node in _index_nodes(term):
        if isinstance(node, IndexConstructor):
            yield node


def abstraction_indices(term: IndexInstantiation) -> tuple[IndexTerm, ...] | None:
    """The indices of the variables an abstraction pattern names, if it is one.

    An instantiation ``A[v(t_1), ..., v(t_n)]`` of a variable at variable
    terms of its sort with pairwise distinct written indices is an
    *abstraction*: matching a value binds ``A`` to the value with every
    free occurrence of those variables made its parameters, so ``A`` has
    no free occurrence of them, as the eigenvariable condition of the
    generalization rule requires (Gentzen 1935; Miller 1991). An index
    is a numeral or an index term over variables bound before the
    occurrence; at match time each must be a distinct number.

    Parameters
    ----------
    term : IndexInstantiation
        An instantiation.

    Returns
    -------
    tuple of IndexTerm or None
        The index of each value, outermost parameter first, or ``None``
        when the body is no variable, a value is no variable term, or two
        values are written alike.
    """
    if not isinstance(term.body, IndexVariable):
        return None
    found: list[IndexTerm] = []
    for value in term.values:
        if not (
            isinstance(value, IndexConstructor)
            and term.sort.is_variable(value.name)
            and len(value.arguments) == 1
        ):
            return None
        index = value.arguments[0]
        if index in found:
            return None
        found.append(index)
    return tuple(found)


def miller_parameters(term: IndexInstantiation) -> tuple[int, ...] | None:
    """The variables an abstraction names by numerals, if it names them so.

    Parameters
    ----------
    term : IndexInstantiation
        An instantiation.

    Returns
    -------
    tuple of int or None
        When the instantiation is an abstraction (`abstraction_indices`)
        whose indices are distinct numerals, those numbers, outermost
        parameter first: matching then binds the body on its own. An index
        below the occurrence's depth names a variable bound around it
        (a pattern in the sense of Miller); any other names a free
        variable of the item. ``None`` otherwise.
    """
    indices = abstraction_indices(term)
    if indices is None:
        return None
    found: list[int] = []
    for index in indices:
        if not isinstance(index, IndexLiteral) or not isinstance(index.value, int):
            return None
        if index.value < 0 or index.value in found:
            return None
        found.append(index.value)
    return tuple(found)


def abstraction_parameters(
    term: IndexInstantiation, binding: Binding
) -> tuple[Ground, ...] | None:
    """The indices of the variables an abstraction names, read under a binding.

    Parameters
    ----------
    term : IndexInstantiation
        An abstraction (`abstraction_indices`).
    binding : Binding
        The variables bound so far.

    Returns
    -------
    tuple of Ground or None
        The value of each index, outermost parameter first, or ``None``
        while an index reads an unbound variable.
    """
    indices = abstraction_indices(term)
    assert indices is not None
    if any(
        variable.name not in binding
        for index in indices
        for variable in _variables(index)
    ):
        return None
    return tuple(evaluate_index(index, binding) for index in indices)


def abstraction_body(
    term: IndexInstantiation, value: Ground, parameters: Sequence[Ground]
) -> Ground | None:
    """The body an abstraction binds when it matches a value.

    The body is the value with every free occurrence of the named
    variables made its parameters, so it has no free occurrence of them:
    the unique body whose instance at those variables is the value and
    which meets the eigenvariable condition. Variables named by indices
    that are not distinct natural numbers determine no unique body.

    Parameters
    ----------
    term : IndexInstantiation
        An abstraction (`abstraction_indices`).
    value : Ground
        The matched value.
    parameters : Sequence of Ground
        The value of each index (`abstraction_parameters`).

    Returns
    -------
    Ground or None
        The body, or ``None`` when an index is no natural number, two are
        one number, the value mentions a variable bound around the
        occurrence that is not named, or it names one of the variables
        other than as a variable of its parameter's sort.
    """
    numbers: list[int] = []
    for number in parameters:
        if (
            not isinstance(number, int)
            or isinstance(number, bool)
            or number < 0
            or number in numbers
        ):
            return None
        numbers.append(number)
    return _ground_binding.abstract(
        value, numbers, term.parameters, term.depth, term.sort
    )


def _unmatchable_instantiation(term: IndexInstantiation, bound: set[str]) -> str:
    """Why a premise cannot match an instantiation, after the premise's name.

    Parameters
    ----------
    term : IndexInstantiation
        An instantiation reading a variable no earlier position binds.
    bound : set of str
        The variables bound before it.

    Returns
    -------
    str
        The reason: an index of an abstraction that nothing fixes, a value
        not written as a variable term, two values written alike, or
        values that nothing fixes.
    """
    shown = render_static(term)
    rule = (
        "; in a premise an instantiation of a variable at distinct variables "
        "abstracts them, binding the variable to the matched term with no free "
        "occurrence of them, and any other instantiation is computed from "
        "variables bound before it"
    )
    indices = abstraction_indices(term)
    unfixed = next(
        (
            index
            for index in indices or ()
            if any(variable.name not in bound for variable in _variables(index))
        ),
        None,
    )
    if unfixed is not None:
        return (
            f"instantiates {shown} at a variable whose index "
            f"{render_static(unfixed)} no earlier premise or position fixes, "
            "so the variable it abstracts is undetermined" + rule
        )
    if isinstance(term.body, IndexVariable) and term.body.name not in bound:
        other = next(
            (
                value
                for value in term.values
                if not (
                    isinstance(value, IndexConstructor)
                    and term.sort.is_variable(value.name)
                    and len(value.arguments) == 1
                )
            ),
            None,
        )
        if other is not None:
            return (
                f"instantiates {shown} at {render_static(other)}, which is not "
                "written as a variable term, so the matched term is an instance "
                "of many bodies or of none" + rule
            )
        return (
            f"instantiates {shown} at one variable twice, so the matched term is "
            "an instance of many bodies or of none" + rule
        )
    return f"instantiates {shown} at terms no earlier premise fixes" + rule


def _bindable(term: IndexTerm, bound: set[str]) -> bool:
    """Check deterministic matching and collect bound variables in order.

    Parameters
    ----------
    term : IndexTerm
        The pattern.
    bound : set of str
        The variables bound before it, extended in place. On failure
        the set may hold variables bound by earlier positions.

    Returns
    -------
    bool
        False when a sum, here or nested, has two summands unbound, or an
        instantiation reads an unbound variable other than the body of an
        abstraction whose indices are bound.
    """
    if isinstance(term, IndexInstantiation):
        indices = abstraction_indices(term)
        if indices is not None and all(
            variable.name in bound
            for index in indices
            for variable in _variables(index)
        ):
            assert isinstance(term.body, IndexVariable)
            bound.add(term.body.name)
            return True
        return all(
            variable.name in bound
            for part in (term.body, *term.values)
            for variable in _variables(part)
        )
    if isinstance(term, IndexConstructor):
        return all(_bindable(argument, bound) for argument in term.arguments)
    for node in _index_nodes(term):
        if isinstance(node, IndexProduct):
            # A product's factors are read, never bound, by a match.
            if any(item.name not in bound for item in node.factors):
                return False
        elif isinstance(node, IndexSum):
            # Check summand occurrences before binding any of them.
            unbound = [
                item
                for item in node.terms
                if any(variable.name not in bound for variable in _variables(item))
            ]
            if len(unbound) > 1 or any(
                isinstance(item, IndexProduct) for item in unbound
            ):
                return False
        elif isinstance(node, IndexVariable):
            bound.add(node.name)
    return True


# ---------------------------------------------------------------------------
# analysis


class FamilyComponent(QiecModel):
    """A strongly connected component of the family dependency graph.

    Parameters
    ----------
    families : tuple of FamilyId
        Its families.
    cyclic : bool
        Whether some rule concludes a family of the component from a
        premise in it.
    linear : bool
        Whether every such rule has at most one premise in the component.
    """

    families: tuple[FamilyId, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    cyclic: bool
    linear: bool


class PresentationAnalysis(QiecModel):
    """What an executor needs to know of a presentation to plan for it.

    Parameters
    ----------
    rules : int
        The number of rules.
    axiom_slots : int
        The number of axiom slots.
    families : int
        The number of judgment forms.
    max_arity : int
        The largest number of premises of a rule.
    size : int
        The number of index-term nodes over all judgments of all rules
        and slots, which bounds the cost of matching every rule once.
    components : tuple of FamilyComponent
        The components of the dependency graph, premises before
        conclusions.
    join_variables : tuple of tuple of ConstructorId and tuple of str
        For each rule, the variables shared by two or more premises,
        which are the attributes its join is on.
    """

    rules: int
    axiom_slots: int
    families: int
    max_arity: int
    size: int
    components: tuple[FamilyComponent, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    join_variables: tuple[tuple[ConstructorId, tuple[str, ...]], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    def recursion(self) -> Recursion:
        """The weakest recursion contract the family structure guarantees.

        The family graph over-approximates the derived hypergraph: if no
        family depends on itself no item does.

        Returns
        -------
        Recursion
            `Acyclic` when no component is cyclic; `LinearCyclic` when
            every cyclic component is linear; `MonotonePolynomial`
            otherwise.
        """
        cyclic = [component for component in self.components if component.cyclic]
        if not cyclic:
            return Acyclic()
        if all(component.linear for component in cyclic):
            return LinearCyclic()
        return MonotonePolynomial()


def _term_size(term: IndexTerm) -> int:
    """The number of nodes of an index term.

    Parameters
    ----------
    term : IndexTerm
        The term.

    Returns
    -------
    int
        Its nodes.
    """
    return sum(1 for _ in _index_nodes(term))


def _components(
    nodes: Sequence[FamilyId], edges: Mapping[FamilyId, Sequence[FamilyId]]
) -> list[list[FamilyId]]:
    """Strongly connected components in dependency order (Tarjan).

    Parameters
    ----------
    nodes : Sequence of FamilyId
        The families.
    edges : Mapping[FamilyId, Sequence of FamilyId]
        For each family, the families its rules conclude from it.

    Returns
    -------
    list of list of FamilyId
        The components, each before every component that depends on it.
    """
    index: dict[FamilyId, int] = {}
    low: dict[FamilyId, int] = {}
    stack: list[FamilyId] = []
    on_stack: set[FamilyId] = set()
    found: list[list[FamilyId]] = []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        work: list[tuple[FamilyId, Iterator[FamilyId]]] = [
            (root, iter(edges.get(root, ())))
        ]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, successors = work[-1]
            advanced = False
            for successor in successors:
                if successor not in index:
                    index[successor] = low[successor] = counter
                    counter += 1
                    stack.append(successor)
                    on_stack.add(successor)
                    work.append((successor, iter(edges.get(successor, ()))))
                    advanced = True
                    break
                if successor in on_stack:
                    low[node] = min(low[node], index[successor])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component: list[FamilyId] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                found.append(component)
    found.reverse()
    return found


# ---------------------------------------------------------------------------
# context structure


class ContextStructure(QiecModel):
    """The structural rules a context admits, as declared data.

    A use of the variables of a context, read from left to right, is
    licensed when it arises from the context in order by the declared
    rules: exchange permutes uses, weakening drops a variable, and
    contraction uses one twice. Nothing is inferred from how a context is
    stored.

    Parameters
    ----------
    exchange : bool
        Whether variables may be used out of order.
    weakening : bool
        Whether a variable may go unused.
    contraction : bool
        Whether a variable may be used more than once.
    """

    exchange: bool = False
    weakening: bool = False
    contraction: bool = False

    def admits(self, required: ContextStructure) -> bool:
        """Whether every rule another structure needs is admitted here.

        Parameters
        ----------
        required : ContextStructure
            The rules a derivation uses.

        Returns
        -------
        bool
            True when each rule used is admitted.
        """
        return (
            (self.exchange or not required.exchange)
            and (self.weakening or not required.weakening)
            and (self.contraction or not required.contraction)
        )


ORDERED = ContextStructure()
"""No structural rule: every variable used once, in order (Lambek)."""

LINEAR = ContextStructure(exchange=True)
"""Exchange only: every variable used exactly once."""

AFFINE = ContextStructure(exchange=True, weakening=True)
"""Exchange and weakening: every variable used at most once."""

RELEVANT = ContextStructure(exchange=True, contraction=True)
"""Exchange and contraction: every variable used at least once."""

CARTESIAN = ContextStructure(exchange=True, weakening=True, contraction=True)
"""Every structural rule."""


# ---------------------------------------------------------------------------
# the presentation


PRESENTATION_PROTOCOL = "quivers.rules"
"""The source protocol of the module a presentation lowers to."""


class RulePresentation(QiecModel):
    """A deduction system stated as QIEC declarations.

    Construction validates the presentation once: the rules are well
    scoped and range restricted, and the lowered families, constructors
    and side conditions pass `validate_module`. The indexes an executor
    reads are built once, on first use.

    Parameters
    ----------
    id : PresentationId
        The presentation's identity.
    name : str
        Its name, which is the name of the module it lowers to.
    index_sorts : tuple of UserIndexSort
        The closed sorts its judgments are indexed by.
    judgments : tuple of JudgmentDecl
        Its judgment forms.
    rules : tuple of Rule
        Its rules, in order.
    axioms : tuple of AxiomSlot
        Its axiom slots.
    conditions : tuple of NamedComputation
        The computations its side conditions and views name.
    structure : ContextStructure
        The structural rules its contexts admit. The default admits none:
        exchange, weakening and contraction are never inferred.
    equations : tuple of Equation
        The equations between open derivations it intends an
        interpretation to preserve.
    laws : StructuralLaws
        The structural laws its items are taken modulo. The default has
        none: two items are equal only when they are the same term.
    abstract : tuple of NamedComputation
        The abstract computations its conditions call, in a checking
        program: members of module parameters, stated and not defined
        (`QiecModule.abstract`). The presentation of a deduction that is
        run has none, since its conditions are closed.
    total : tuple of NamedComputation
        The recursive computations its conditions call, with every
        computation they reach, each proved total by the size-change
        check (`quivers.qiec.totality`); every reader decides a condition
        with them (`guard_evaluator`).
    normal_forms : SlotNormalForms
        The item constructors whose slots read terms by their normal forms,
        and the module's computations that normalize them. The default has
        none: every slot reads its terms as built.

    Raises
    ------
    didactic.api.ValidationError
        If an identity or name repeats, a judgment names an unknown form
        or has the wrong number of arguments, a variable of a conclusion
        or side condition is not bound by the premises or the telescope,
        a pattern cannot be matched deterministically, a side condition
        is not a pure ``Bool`` computation of matching parameters, or the
        lowered module fails the QIEC checker.
    """

    id: PresentationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    index_sorts: tuple[UserIndexSort, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    judgments: tuple[JudgmentDecl, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    rules: tuple[Rule, ...] = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    axioms: tuple[AxiomSlot, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    conditions: tuple[NamedComputation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    structure: ContextStructure = dx.field(
        default=ORDERED, opaque=True, extras=OPAQUE_BY_VALUE
    )
    equations: tuple[Equation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    laws: StructuralLaws = dx.field(
        default=StructuralLaws(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    abstract: tuple[NamedComputation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    total: tuple[NamedComputation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    normal_forms: SlotNormalForms = dx.field(
        default=SlotNormalForms(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def normal_arguments(
        self, family: FamilyId, arguments: tuple[Ground, ...]
    ) -> tuple[Ground, ...]:
        """An item's arguments as its normalized slots store them.

        Parameters
        ----------
        family : FamilyId
            The item's judgment form.
        arguments : tuple of Ground
            Its ground arguments.

        Returns
        -------
        tuple of Ground
            The arguments with each term in a ``terms=normalized`` slot
            replaced by its normal form, evaluated by the run's active
            normalizer (`quivers.qiec._slot_normal_forms`); the arguments
            themselves when no slot normalizes.

        Raises
        ------
        quivers.qiec._slot_normal_forms.InactiveNormalForms
            If slots normalize and no run evaluates their normalizers.
        """
        if not self.normal_forms:
            return arguments
        return active_normalizer(self.normal_forms).arguments(family, arguments)

    @cached_property
    def quotient(self) -> StructuralQuotient | None:
        """The quotient of ground item terms by the presentation's laws.

        Returns
        -------
        StructuralQuotient or None
            The quotient, or ``None`` when the presentation has no laws.
        """
        return quotient_of(self.laws)

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Validate the presentation once, by its own rules and by QIEC.

        Raises
        ------
        ValueError
            If the presentation is ill-formed.
        """
        _validate_presentation(self)

    # ---- lowering -------------------------------------------------------

    @cached_property
    def computed_weight_rules(self) -> tuple[Rule, ...]:
        """Rules requiring an executable, telescope-dependent weight.

        Returns
        -------
        tuple of Rule
            The rules in presentation order.
        """
        return tuple(
            rule for rule in self.rules if isinstance(rule.weight, ComputedRuleWeight)
        )

    @cached_property
    def constructors_by_id(self) -> Mapping[ConstructorId, Rule | AxiomSlot]:
        """Every rule and slot by its identity.

        Returns
        -------
        Mapping[ConstructorId, Rule or AxiomSlot]
            Read-only; built once.
        """
        table: dict[ConstructorId, Rule | AxiomSlot] = {}
        for item in (*self.rules, *self.axioms):
            table[item.id] = item
        return MappingProxyType(table)

    @cached_property
    def judgments_by_id(self) -> Mapping[FamilyId, JudgmentDecl]:
        """Every judgment form by its identity.

        Returns
        -------
        Mapping[FamilyId, JudgmentDecl]
            Read-only; built once.
        """
        return MappingProxyType({judgment.id: judgment for judgment in self.judgments})

    @cached_property
    def conditions_by_id(self) -> Mapping[ComputationId, NamedComputation]:
        """Every side condition's computation by its identity.

        Returns
        -------
        Mapping[ComputationId, NamedComputation]
            Read-only; built once.
        """
        return MappingProxyType({item.id: item for item in self.conditions})

    def view_computation(self, view: RuleView) -> NamedComputation:
        """The computation a rule's view applies.

        Parameters
        ----------
        view : RuleView
            A view of one of the presentation's rules.

        Returns
        -------
        NamedComputation
            The condition it names.

        Raises
        ------
        RuleError
            If it names no condition of the presentation.
        """
        found = (
            None
            if view.computation is None
            else self.conditions_by_id.get(view.computation)
        )
        if found is None:
            raise RuleError(
                f"the view of {view.described} names no computation the "
                "presentation carries"
            )
        return found

    @cached_property
    def view_images(self) -> Callable[[RuleView, tuple[Ground, ...]], Ground]:
        """The image of ground values under a view, evaluated once per tuple.

        Returns
        -------
        Callable
            ``(view, values) -> image``, which holds the images of the
            tuples it met last.
        """
        from quivers.qiec._deduction_guards import view_image

        def image(view: RuleView, values: tuple[Ground, ...]) -> Ground:
            """Evaluate one view at its arguments' values.

            Parameters
            ----------
            view : RuleView
                The view.
            values : tuple of Ground
                The values.

            Returns
            -------
            Ground
                Their image.
            """
            return view_image(self, self.view_computation(view), values)

        return lru_cache(maxsize=VIEW_IMAGES)(image)

    def declarations(
        self,
    ) -> tuple[tuple[FamilyDecl, ...], tuple[ConstructorDecl, ...]]:
        """The QIEC families and constructors of the presentation.

        Each judgment form is a closed family whose constructors are the
        rules and slots that conclude it. A rule's fields are its premises,
        named ``premise0``, ``premise1``, ..., then its value fields; a
        premise's field type is its judgment's family applied to the
        premise arguments.

        Returns
        -------
        tuple of tuple of FamilyDecl and tuple of ConstructorDecl
            The families and the constructors.
        """
        return self._declarations

    @cached_property
    def _declarations(
        self,
    ) -> tuple[tuple[FamilyDecl, ...], tuple[ConstructorDecl, ...]]:
        """Return the lowered declarations for this immutable presentation.

        Returns
        -------
        tuple of tuple of FamilyDecl and tuple of ConstructorDecl
            The declarations, reused for subsequent folds and checks.
        """
        return _lower(self)

    def to_module(self) -> QiecModule:
        """The QIEC module of the presentation.

        Returns
        -------
        QiecModule
            Its index sorts, families, constructors and conditions, with
            the recursive computations the conditions carry and the
            abstract computations they call, which make it a checking
            program.

        Raises
        ------
        RuleError
            If term guards do not agree on their owned item declarations.
        """
        families, constructors = self.declarations()
        if self.conditions:
            from quivers.qiec._deduction_guards import _TermGuard

            captures = tuple(
                guard for guard in self.conditions if isinstance(guard, _TermGuard)
            )
            if captures:
                first = captures[0]
                if first.item_family.name != member_name(self.name, "Item") or any(
                    guard.item_family != first.item_family
                    or guard.item_constructors != first.item_constructors
                    for guard in captures[1:]
                ):
                    raise RuleError("term guards require one shared owned item family")
                captured_families: dict[FamilyId, FamilyDecl] = {}
                captured_constructors: dict[ConstructorId, ConstructorDecl] = {}
                for guard in captures:
                    guard_families, guard_constructors = guard.declarations
                    for family in guard_families:
                        if captured_families.setdefault(family.id, family) != family:
                            raise RuleError(
                                f"term guards capture two declarations of {family.name}"
                            )
                    for constructor in guard_constructors:
                        if (
                            captured_constructors.setdefault(
                                constructor.id, constructor
                            )
                            != constructor
                        ):
                            raise RuleError(
                                "term guards capture two declarations of "
                                f"{constructor.name}"
                            )
                families = (*families, *captured_families.values())
                constructors = (*constructors, *captured_constructors.values())
        return QiecModule(
            module=self.name,
            source_protocol=PRESENTATION_PROTOCOL,
            index_sorts=self.index_sorts,
            families=families,
            constructors=constructors,
            computations=(*self.conditions, *self.total, *self.abstract),
            checking=bool(self.abstract),
            abstract=tuple(item.id for item in self.abstract),
        )

    def guard_evaluator(self) -> Evaluator:
        """An evaluator that decides the presentation's conditions.

        A condition that calls a recursive computation the presentation
        carries resolves the call in the presentation's module; a
        condition that calls nothing needs no module.

        Returns
        -------
        Evaluator
            A fresh evaluator over the presentation's module when it
            carries recursive computations, and over none otherwise.
        """
        if not self.total:
            return Evaluator()
        return Evaluator(module=self._guard_module)

    @cached_property
    def _guard_module(self) -> QiecModule:
        """The module whose computations a condition's calls resolve to.

        Returns
        -------
        QiecModule
            The presentation's module (`to_module`), built once.
        """
        return self.to_module()

    @cached_property
    def registry(self) -> KernelRegistry:
        """The QIEC registry of the lowered module, resolved once.

        Returns
        -------
        KernelRegistry
            The registry derivations are checked against.
        """
        return validate_module(self.to_module())

    # ---- indexes --------------------------------------------------------

    @cached_property
    def rules_by_conclusion(self) -> Mapping[FamilyId, tuple[Rule, ...]]:
        """The rules that conclude each judgment form.

        Returns
        -------
        Mapping[FamilyId, tuple of Rule]
            Read-only; built once.
        """
        table: dict[FamilyId, list[Rule]] = {}
        for rule in self.rules:
            table.setdefault(rule.conclusion.family, []).append(rule)
        return MappingProxyType({key: tuple(value) for key, value in table.items()})

    @cached_property
    def rules_by_premise(self) -> Mapping[FamilyId, tuple[tuple[Rule, int], ...]]:
        """The rules and premise positions that each judgment form can fill.

        Returns
        -------
        Mapping[FamilyId, tuple of tuple of Rule and int]
            Read-only; built once.
        """
        table: dict[FamilyId, list[tuple[Rule, int]]] = {}
        for rule in self.rules:
            for position, premise in enumerate(rule.premises):
                table.setdefault(premise.judgment.family, []).append((rule, position))
        return MappingProxyType({key: tuple(value) for key, value in table.items()})

    @cached_property
    def analysis(self) -> PresentationAnalysis:
        """Sizes, components and join variables, for planning.

        Returns
        -------
        PresentationAnalysis
            Built once in time linear in the presentation.
        """
        return _analyse(self)


def _lower(
    presentation: RulePresentation,
) -> tuple[tuple[FamilyDecl, ...], tuple[ConstructorDecl, ...]]:
    """The QIEC declarations of a presentation.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.

    Returns
    -------
    tuple of tuple of FamilyDecl and tuple of ConstructorDecl
        The families and constructors.
    """
    forms = {judgment.id: judgment for judgment in presentation.judgments}
    families = {judgment.id: judgment for judgment in presentation.judgments}
    owned: dict[FamilyId, list[ConstructorId]] = {key: [] for key in families}
    constructors: list[ConstructorDecl] = []
    for rule in presentation.rules:
        fields = (
            tuple(
                FieldDef(
                    name=f"premise{position}",
                    type=_judgment_type(premise.judgment, forms),
                )
                for position, premise in enumerate(rule.premises)
            )
            + rule.values
        )
        owned[rule.conclusion.family].append(rule.id)
        constructors.append(
            ConstructorDecl(
                id=rule.id,
                family=rule.conclusion.family,
                name=rule.name,
                telescope=rule.telescope,
                fields=fields,
                result_indices=rule.conclusion.arguments,
            )
        )
    for slot in presentation.axioms:
        owned[slot.judgment.family].append(slot.id)
        constructors.append(
            ConstructorDecl(
                id=slot.id,
                family=slot.judgment.family,
                name=slot.name,
                telescope=slot.telescope,
                fields=slot.values,
                result_indices=slot.judgment.arguments,
            )
        )
    declared = tuple(
        FamilyDecl(
            id=judgment.id,
            name=judgment.name,
            parameters=(),
            indices=_family_indices(judgment),
            constructors=tuple(owned[judgment.id]),
        )
        for judgment in presentation.judgments
    )
    return declared, tuple(constructors)


def _family_indices(form: JudgmentDecl) -> Telescope:
    """The index binders of a judgment form's family.

    They are named ``<form>.<argument>`` so that no rule's schematic
    variable shadows them, which the QIEC checker forbids.

    Parameters
    ----------
    form : JudgmentDecl
        The judgment form.

    Returns
    -------
    Telescope
        The renamed binders.
    """
    return tuple(
        binder.with_(name=f"{form.name}.{binder.name}") for binder in form.indices
    )


def _judgment_type(
    judgment: Judgment, forms: Mapping[FamilyId, JudgmentDecl]
) -> TypeApplication:
    """The type of a proof of a judgment.

    Parameters
    ----------
    judgment : Judgment
        The judgment.
    forms : Mapping[FamilyId, JudgmentDecl]
        The judgment forms.

    Returns
    -------
    TypeApplication
        The family's type constructor applied to the arguments.
    """
    form = forms[judgment.family]
    family = FamilyDecl(
        id=form.id,
        name=form.name,
        parameters=(),
        indices=_family_indices(form),
        constructors=(),
    )
    return TypeApplication(
        constructor=family.type_constructor, arguments=judgment.arguments
    )


def _validate_presentation(presentation: RulePresentation) -> None:
    """Check a presentation by its own rules and by the QIEC checker.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.

    Raises
    ------
    RuleError
        If it is ill-formed.
    """
    forms = {judgment.id: judgment for judgment in presentation.judgments}
    if len(forms) != len(presentation.judgments):
        raise RuleError("a judgment form repeats")
    identities = [item.id for item in (*presentation.rules, *presentation.axioms)]
    if len(set(identities)) != len(identities):
        raise RuleError("a rule or slot identity repeats")
    names = [item.name for item in (*presentation.rules, *presentation.axioms)]
    if len(set(names)) != len(names):
        raise RuleError("a rule or slot name repeats")
    schematic = False

    def check_judgment(judgment: Judgment, where: str) -> None:
        """Require a known form and its number of arguments.

        Parameters
        ----------
        judgment : Judgment
            The judgment.
        where : str
            Where it occurs, for the diagnostic.

        Raises
        ------
        RuleError
            If the form is unknown or the arity differs.
        """
        form = forms.get(judgment.family)
        if form is None:
            raise RuleError(f"{where} names an unknown judgment form")
        for argument in judgment.arguments:
            if any(not item.arguments for item in _constructors(argument)):
                raise RuleError(
                    f"{where} applies a nullary index constructor; write it as an "
                    "IndexLiteral, its canonical form"
                )
        if len(judgment.arguments) != len(form.indices):
            raise RuleError(
                f"{where} gives {len(judgment.arguments)} arguments to "
                f"{form.name!r}, which takes {len(form.indices)}"
            )

    for rule in presentation.rules:
        if rule.weight is not None and not isinstance(
            rule.weight, (ParameterId, ComputedRuleWeight)
        ):
            raise RuleError(f"rule {rule.name!r} has an invalid weight descriptor")
        bound: set[str] = set()
        for position, premise in enumerate(rule.premises):
            for hypothesis in premise.hypotheses:
                check_judgment(
                    hypothesis, f"hypothesis of premise {position} of {rule.name!r}"
                )
            check_judgment(premise.judgment, f"premise {position} of {rule.name!r}")
            for argument in premise.judgment.arguments:
                before = set(bound)
                if not _bindable(argument, bound):
                    computed = next(
                        (
                            node
                            for node in _index_nodes(argument)
                            if isinstance(node, IndexInstantiation)
                            and any(
                                variable.name not in before
                                for variable in _variables(node)
                            )
                        ),
                        None,
                    )
                    if computed is not None:
                        raise RuleError(
                            f"premise {position} of {rule.name!r} "
                            + _unmatchable_instantiation(computed, before)
                        )
                    raise RuleError(
                        f"premise {position} of {rule.name!r} has a sum with two "
                        "unbound summands, so it does not match deterministically"
                    )
        _check_views(rule, bound, presentation)
        check_judgment(rule.conclusion, f"the conclusion of {rule.name!r}")
        telescope = {binder.name for binder in rule.telescope}
        used = {
            variable.name
            for judgment in (
                rule.conclusion,
                *(premise.judgment for premise in rule.premises),
                *(h for premise in rule.premises for h in premise.hypotheses),
            )
            for argument in judgment.arguments
            for variable in _variables(argument)
        } | {
            variable.name
            for view in rule.views
            for variable in _variables(view.pattern)
        }
        if not used <= telescope:
            raise RuleError(
                f"{rule.name!r} uses variables {sorted(used - telescope)} that its "
                "telescope does not declare"
            )
        conclusion = {
            variable.name
            for argument in rule.conclusion.arguments
            for variable in _variables(argument)
        }
        _check_scopes(rule, used, set(bound))
        # A variable of a hypothesis is fixed by the derivation that
        # discharges it, as in an introduction rule; grounding forward
        # from closed items cannot find it, and the reference
        # interpretation refuses such rules.
        bound |= {
            variable.name
            for premise in rule.premises
            for hypothesis in premise.hypotheses
            for argument in hypothesis.arguments
            for variable in _variables(argument)
        }
        _check_schematic(rule, conclusion - bound, presentation)
        schematic = schematic or bool(conclusion - bound)
        if rule.side_condition is not None:
            _check_side_condition(rule, bound, presentation)
    for slot in presentation.axioms:
        check_judgment(slot.judgment, f"slot {slot.name!r}")
        used = {
            variable.name
            for argument in slot.judgment.arguments
            for variable in _variables(argument)
        }
        if not used <= {binder.name for binder in slot.telescope}:
            raise RuleError(f"slot {slot.name!r} uses variables it does not declare")
    _check_laws(presentation)
    _check_groundness(presentation, schematic)
    validate_module(presentation.to_module())


def _check_views(rule: Rule, bound: set[str], presentation: RulePresentation) -> None:
    """Require each view of a rule to be a function of what is bound before it.

    Parameters
    ----------
    rule : Rule
        The rule.
    bound : set of str
        The variables its premises bind, extended in place by those each
        view's pattern binds.
    presentation : RulePresentation
        The presentation the rule belongs to.

    Raises
    ------
    RuleError
        If a view reads a variable nothing before it binds, its pattern
        does not match deterministically, its hidden variable is neither
        its one argument nor its pattern, or its computation is not
        carried, has static parameters, effects or another number of
        parameters than the view has arguments, captures no declarations,
        reads an argument at another type, or reads an item under
        structural laws, where the item stands for its class.
    """
    from quivers.qiec._deduction_guards import _TermGuard, matched_type

    for view in rule.views:
        where = f"the view of {view.described} in {rule.name!r}"
        if view.arguments != (view.hidden,) and not (
            isinstance(view.pattern, IndexVariable)
            and view.pattern.name == view.hidden
            and view.hidden not in bound
        ):
            raise RuleError(
                f"{where} hides {view.hidden!r}, which is neither the one value it "
                "reads nor a result of its own"
            )
        unbound = [name for name in view.arguments if name not in bound]
        if unbound:
            raise RuleError(
                f"{where} reads {unbound[0]!r}, a variable no premise and no "
                "earlier view binds"
            )
        if any(not item.arguments for item in _constructors(view.pattern)):
            raise RuleError(
                f"{where} matches a nullary index constructor; write it as an "
                "IndexLiteral, its canonical form"
            )
        if not _bindable(view.pattern, bound):
            raise RuleError(f"{where} has a pattern that does not match by itself")
        if view.computation is None:
            continue
        computation = presentation.view_computation(view)
        if not isinstance(computation, _TermGuard):
            raise RuleError(f"{where} carries no declarations of the terms it reads")
        if computation.telescope or len(computation.parameters) != len(view.arguments):
            raise RuleError(
                f"{where} is not a computation of {len(view.arguments)} value(s)"
            )
        if computation.type.effects != EMPTY_ROW:
            raise RuleError(f"{where} is not pure")
        for name, parameter in zip(view.arguments, computation.parameters, strict=True):
            read = matched_type(computation, presentation, rule, name)
            if read != parameter.type:
                raise RuleError(f"{where} reads {name!r} at another type")
            if read == computation.item_type and presentation.laws:
                raise RuleError(
                    f"{where} reads the item {name!r}; under the structural laws of "
                    f"{', '.join(map(repr, presentation.laws.views))} an item stands "
                    "for every item its class holds, and a value computed from one "
                    "of them need not agree on the others"
                )


def _check_scopes(rule: Rule, used: set[str], bound: set[str]) -> None:
    """Refuse a scope whose variable or bound a rule cannot give.

    Parameters
    ----------
    rule : Rule
        The rule.
    used : set of str
        The variables its judgments mention.
    bound : set of str
        The variables its premises bind.

    Raises
    ------
    RuleError
        If a scope repeats a variable, names a variable the rule does not
        use, instantiates it at different numbers of variables, or bounds
        it by a number no premise binds, which no forward search knows
        when the rule fires.
    """
    seen: set[str] = set()
    for scope in rule.scopes:
        if scope.variable in seen:
            raise RuleError(f"{rule.name!r} scopes {scope.variable!r} twice")
        seen.add(scope.variable)
        if scope.variable not in used:
            raise RuleError(
                f"{rule.name!r} scopes {scope.variable!r}, which none of its "
                "judgments mentions"
            )
        scope_sort(rule, scope)
        if scope.bound not in bound:
            raise RuleError(
                f"{rule.name!r} scopes {scope.variable!r} below {scope.bound!r}, "
                "which no premise binds; the bound is the number of parameters "
                "an item has introduced, so a premise has to fix it before the "
                "rule fires"
            )
        scope_width(rule, scope)


def schematic_variables(rule: Rule) -> tuple[str, ...]:
    """The variables of a rule's conclusion that no premise or view binds.

    Such a variable is schematic: the rule stands for its instances at
    every value of it, and a derivation fixes it later, by unification.

    Parameters
    ----------
    rule : Rule
        The rule.

    Returns
    -------
    tuple of str
        The schematic variables, in order of first occurrence in the
        conclusion.
    """
    bound = {
        variable.name
        for premise in rule.premises
        for judgment in (premise.judgment, *premise.hypotheses)
        for argument in judgment.arguments
        for variable in _variables(argument)
    } | {variable.name for view in rule.views for variable in _variables(view.pattern)}
    return tuple(
        dict.fromkeys(
            variable.name
            for argument in rule.conclusion.arguments
            for variable in _variables(argument)
            if variable.name not in bound
        )
    )


def is_schematic(presentation: RulePresentation) -> bool:
    """Whether some rule of a presentation has a schematic variable.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.

    Returns
    -------
    bool
        Whether its items may hold metavariables, so that only the finite
        Boolean witness search runs it.
    """
    return any(schematic_variables(rule) for rule in presentation.rules)


def _check_schematic(
    rule: Rule, schematic: set[str], presentation: RulePresentation
) -> None:
    """Refuse a schematic variable whose instances unification cannot find.

    Parameters
    ----------
    rule : Rule
        The rule.
    schematic : set of str
        Its conclusion variables that no premise binds.
    presentation : RulePresentation
        Its presentation.

    Raises
    ------
    RuleError
        If a schematic variable is a natural number, which an index sum
        would have to solve for, or the body of a scope the conclusion
        instantiates; or the rule has hypothetical premises, whose
        discharge the forward search does not unify.
    """
    if not schematic:
        return
    binders = {binder.name: binder for binder in rule.telescope}
    for name in sorted(schematic):
        binder = binders[name]
        assert isinstance(binder, IndexBinder)
        if isinstance(binder.sort, NatSort):
            raise RuleError(
                f"the conclusion of {rule.name!r} uses the number {name!r}, which no "
                "premise binds; a schematic variable must be a term, since an open "
                "number cannot be solved for in an index sum"
            )
    for argument in rule.conclusion.arguments:
        for node in _index_nodes(argument):
            if (
                isinstance(node, IndexInstantiation)
                and node.values
                and isinstance(node.body, IndexVariable)
                and node.body.name in schematic
            ):
                raise RuleError(
                    f"the conclusion of {rule.name!r} instantiates "
                    f"{node.body.name!r}, which no premise binds; a schematic "
                    "variable stands for a term, and a body to instantiate "
                    "comes from a premise"
                )
    if any(
        premise.hypotheses for item in presentation.rules for premise in item.premises
    ):
        raise RuleError(
            f"the conclusion of {rule.name!r} uses {', '.join(sorted(schematic))}, "
            "which no "
            "premise binds, and the deduction has hypothetical premises, whose "
            "discharge the search over schematic items does not unify"
        )


def open_slots(presentation: RulePresentation) -> frozenset[tuple[FamilyId, int]]:
    """The judgment arguments that may hold a metavariable.

    An argument of a judgment is open when a rule concludes there a
    variable a match may leave a metavariable (`open_variables`): a
    schematic variable, or one every premise occurrence of which lies in
    an open argument; inputs are ground. This is a mode analysis in the sense of
    logic programming: sound, and coarse, since a whole argument is open
    when any part of it may be.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.

    Returns
    -------
    frozenset of tuple of FamilyId and int
        The open arguments, by judgment form and position.
    """
    found: set[tuple[FamilyId, int]] = set()
    changed = True
    while changed:
        changed = False
        for rule in presentation.rules:
            opened = set(schematic_variables(rule)) | open_variables(rule, found)
            for index, argument in enumerate(rule.conclusion.arguments):
                slot = (rule.conclusion.family, index)
                if slot not in found and any(
                    variable.name in opened for variable in _variables(argument)
                ):
                    found.add(slot)
                    changed = True
    return frozenset(found)


def open_variables(rule: Rule, slots: Set[tuple[FamilyId, int]]) -> set[str]:
    """The variables of a rule a match may bind to a term with a metavariable.

    A variable is ground once the premises are matched if one of its
    occurrences lies in an argument that is not open: an item holds a
    ground term there, so the match fixes the variable to a ground value
    whatever the other occurrences meet. So does an occurrence in a view's
    pattern, which matches the image of a ground value. A variable every
    occurrence of which lies in an open argument may be left a
    metavariable, and so may a schematic variable.

    Parameters
    ----------
    rule : Rule
        The rule.
    slots : Set of tuple of FamilyId and int
        The open arguments.

    Returns
    -------
    set of str
        The variables a match may bind to a term with a metavariable.
    """
    opened: set[str] = set()
    closed: set[str] = set()
    for premise in rule.premises:
        for index, argument in enumerate(premise.judgment.arguments):
            names = {variable.name for variable in _variables(argument)}
            if (premise.judgment.family, index) in slots:
                opened |= names
            else:
                closed |= names
    for view in rule.views:
        closed |= {variable.name for variable in _variables(view.pattern)}
    return (opened - closed) | set(schematic_variables(rule))


def _check_groundness(presentation: RulePresentation, schematic: bool) -> None:
    """Refuse a side condition that may read a metavariable.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    schematic : bool
        Whether some rule has a schematic variable, which the caller's
        scan of the rules has found; without one every item is ground.

    Raises
    ------
    RuleError
        If a rule's side condition, a view or a scope's bound reads a variable that
        a premise may bind to a term with a metavariable, which it cannot
        decide before the variable is fixed.
    """
    if not schematic:
        return
    slots = open_slots(presentation)
    for rule in presentation.rules:
        opened = open_variables(rule, slots)
        for scope in rule.scopes:
            if scope.bound in opened:
                raise RuleError(
                    f"the scope of {scope.variable!r} in {rule.name!r} is bounded "
                    f"by {scope.bound!r}, which a premise may bind to a term a "
                    "schematic rule left open; a scope is bounded by a number"
                )
        # A view reads its value before its own and later patterns bind.
        unread = open_variables(rule.with_(views=()), slots)
        for view in rule.views:
            left_open = [name for name in view.arguments if name in unread]
            if left_open:
                raise RuleError(
                    f"a view of {rule.name!r} reads {left_open[0]!r}, which a "
                    "premise may bind to a term a schematic rule left open; a view "
                    "is computed on ground terms only"
                )
            unread -= {variable.name for variable in _variables(view.pattern)}
        condition = rule.side_condition
        for name in () if condition is None else condition.arguments:
            if name in opened:
                raise RuleError(
                    f"the side condition of {rule.name!r} reads {name!r}, which a "
                    "premise may bind to a term a schematic rule left open; a "
                    "condition is decided on ground terms only"
                )
        judgments = (
            *((premise.judgment, True) for premise in rule.premises),
            (rule.conclusion, False),
        )
        for judgment, premise in judgments:
            for index, argument in enumerate(judgment.arguments):
                for node in _index_nodes(argument):
                    if not isinstance(node, IndexSum | IndexProduct):
                        continue
                    names = sorted(
                        variable.name
                        for variable in _variables(node)
                        if variable.name in opened
                    )
                    at_open = premise and (judgment.family, index) in slots
                    if names or at_open:
                        culprit = names[0] if names else render_static(node)
                        raise RuleError(
                            f"rule {rule.name!r} does arithmetic on {culprit!r}, "
                            "which may be a term a schematic rule left open; "
                            "arithmetic is decided on numbers only"
                        )


def _check_laws(presentation: RulePresentation) -> None:
    """Require a presentation's structural laws to be admissible.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.

    Raises
    ------
    RuleError
        If the template of an operation is not an application in which each
        of its variables occurs once, two operations or laws share a name, a
        law is neither permutative nor a unit law, the unit laws do not
        respect the others, or the class limit is not positive.
    """
    laws = presentation.laws
    if laws.class_limit < 1:
        raise RuleError("the structural class limit must be positive")
    if len(laws.views) != len(laws.theories):
        raise RuleError("each structural view names the theory it maps")
    constructors = {
        name for sort in presentation.index_sorts for name in sort.constructors
    }
    templates: dict[str, IndexConstructor] = {}
    for operation in laws.operations:
        template = operation.template
        if (
            not isinstance(template, IndexConstructor) or not template.arguments
            if operation.holes
            else not isinstance(template, IndexConstructor | IndexLiteral)
        ):
            raise RuleError(
                f"structural operation {operation.name!r} has no application as "
                "its template"
            )
        unknown = {item.name for item in _constructors(template)} - constructors
        if unknown:
            raise RuleError(
                f"the template of {operation.name!r} applies {sorted(unknown)}, "
                "which no index sort declares"
            )
        occurrences = Counter(item.name for item in _variables(template))
        if sorted(occurrences) != sorted(operation.holes) or any(
            count != 1 for count in occurrences.values()
        ):
            raise RuleError(
                f"the template of {operation.name!r} uses each of its inputs "
                f"{list(operation.holes)} exactly once and no other variable"
            )
        if operation.name in templates:
            raise RuleError(f"structural operation {operation.name!r} repeats")
        templates[operation.name] = template
    names = [law.name for law in laws.laws]
    if len(set(names)) != len(names):
        raise RuleError("a structural law name repeats")
    for law in laws.laws:
        sides = (law.lhs, law.rhs)
        variables = [Counter(item.name for item in _variables(side)) for side in sides]
        heads = [Counter(item.name for item in _constructors(side)) for side in sides]
        if not any(isinstance(side, IndexVariable) for side in sides) and (
            variables[0] != variables[1] or heads[0] != heads[1]
        ):
            raise RuleError(
                f"structural law {law.name!r} of {law.origin!r} is not permutative"
            )
        if sorted(variables[0]) != sorted(law.variables):
            raise RuleError(
                f"structural law {law.name!r} declares variables "
                f"{list(law.variables)} and uses {sorted(variables[0])}"
            )
    try:
        quotient = quotient_of(laws)
    except ValueError as error:
        raise RuleError(str(error)) from error
    incoherent = None if quotient is None else quotient.incoherence()
    if incoherent is not None:
        (law,) = (law for law in laws.laws if law.name == incoherent.law)
        raise RuleError(
            f"the unit laws do not respect the structural law {law.local!r} of "
            f"{law.origin!r}: {incoherent.reason}, so a class of items would have "
            "no one member without units"
        )


def named_conditions(presentation: RulePresentation) -> tuple[SideCondition, ...]:
    """The side conditions of a presentation's rules.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.

    Returns
    -------
    tuple of SideCondition
        One per rule that has one, in rule order.
    """
    return tuple(
        rule.side_condition for rule in presentation.rules if rule.side_condition
    )


def _check_side_condition(
    rule: Rule,
    bound: set[str],
    presentation: RulePresentation,
) -> None:
    """Require a side condition to be a pure ``Bool`` computation of the rule.

    Under structural laws a matched term stands for its class, and a
    condition that reads a term would read one member's written shape,
    which the laws leave open, so it may read only natural numbers and
    value fields.

    Parameters
    ----------
    rule : Rule
        The rule.
    bound : set of str
        The variables its premises bind.
    presentation : RulePresentation
        The presentation the rule belongs to, with its conditions and laws.

    Raises
    ------
    RuleError
        If the computation is unknown, has a telescope, is not pure, does
        not return ``Bool``, its parameters do not match the arguments,
        or under structural laws it reads a term.
    """
    from quivers.qiec._deduction_guards import matched_type

    condition = rule.side_condition
    assert condition is not None
    computation = presentation.conditions_by_id.get(condition.computation)
    if computation is None:
        raise RuleError(
            f"the side condition of {rule.name!r} names an unknown computation"
        )
    if computation.telescope:
        raise RuleError(f"the side condition of {rule.name!r} has a telescope")
    if computation.type.effects != EMPTY_ROW or computation.type.result != BOOL:
        raise RuleError(f"the side condition of {rule.name!r} is not a pure Bool")
    if len(computation.parameters) != len(condition.arguments):
        raise RuleError(f"the side condition of {rule.name!r} takes another arity")
    binders = {binder.name: binder for binder in rule.telescope}
    fields = {field.name: field for field in rule.values}
    for name, parameter in zip(
        condition.arguments, computation.parameters, strict=True
    ):
        if name in fields:
            if fields[name].type != parameter.type:
                raise RuleError(
                    f"the side condition of {rule.name!r} takes {name!r} at another type"
                )
            continue
        binder = binders.get(name)
        if binder is None or name not in bound:
            raise RuleError(
                f"the side condition of {rule.name!r} reads {name!r}, which the "
                "premises do not bind"
            )
        assert isinstance(binder, IndexBinder)
        if presentation.laws and isinstance(binder.sort, UserIndexSort):
            raise RuleError(
                f"the side condition of {rule.name!r} reads the term {name!r}, but "
                "under structural laws a term stands for its class and a condition "
                "would read one member's written shape; read numbers, strings or "
                "value fields only"
            )
        expected = matched_type(computation, presentation, rule, name)
        if parameter.type != expected:
            raise RuleError(
                f"the side condition of {rule.name!r} takes {name!r} at another type"
            )


def _analyse(presentation: RulePresentation) -> PresentationAnalysis:
    """Sizes, components and join variables of a presentation.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.

    Returns
    -------
    PresentationAnalysis
        The analysis.
    """
    edges: dict[FamilyId, list[FamilyId]] = {}
    for rule in presentation.rules:
        for premise in rule.premises:
            edges.setdefault(premise.judgment.family, []).append(rule.conclusion.family)
    order = _components([judgment.id for judgment in presentation.judgments], edges)
    member = {family: index for index, group in enumerate(order) for family in group}
    cyclic = [False] * len(order)
    linear = [True] * len(order)
    for rule in presentation.rules:
        component = member[rule.conclusion.family]
        inside = sum(
            1
            for premise in rule.premises
            if member[premise.judgment.family] == component
        )
        if inside:
            cyclic[component] = True
        if inside > 1:
            linear[component] = False
    joins: list[tuple[ConstructorId, tuple[str, ...]]] = []
    for rule in presentation.rules:
        counts: dict[str, int] = {}
        for premise in rule.premises:
            names = {
                variable.name
                for argument in premise.judgment.arguments
                for variable in _variables(argument)
            }
            for name in names:
                counts[name] = counts.get(name, 0) + 1
        joins.append(
            (rule.id, tuple(sorted(name for name, n in counts.items() if n > 1)))
        )
    size = sum(
        _term_size(argument)
        for rule in presentation.rules
        for judgment in (rule.conclusion, *(p.judgment for p in rule.premises))
        for argument in judgment.arguments
    ) + sum(
        _term_size(argument)
        for slot in presentation.axioms
        for argument in slot.judgment.arguments
    )
    return PresentationAnalysis(
        rules=len(presentation.rules),
        axiom_slots=len(presentation.axioms),
        families=len(presentation.judgments),
        max_arity=max((rule.arity for rule in presentation.rules), default=0),
        size=size,
        components=tuple(
            FamilyComponent(
                families=tuple(group), cyclic=cyclic[index], linear=linear[index]
            )
            for index, group in enumerate(order)
        ),
        join_variables=tuple(joins),
    )


# ---------------------------------------------------------------------------
# the cost of presentation work


_BUILD_OPTIMALITY = Unresolved(
    obligation="a matching bound for construction including QIEC validation"
)
_FOLD_OPTIMALITY = Unresolved(
    obligation="matching bounds for the stated fold and tape costs"
)

PRESENTATION_WORK = ComplexityClaim(
    query="presentation construction with cold indexes and an unscoped closed fold",
    parameters=(
        ComplexityParameter(
            name="P",
            meaning=(
                "words in presentation and lowered declarations by occurrence, "
                "including families, premises, hypotheses, telescopes, "
                "axiom and rule value fields, and index and type syntax"
            ),
        ),
        ComplexityParameter(name="V", meaning="work of existing validation routines"),
        ComplexityParameter(
            name="W", meaning="storage of existing validation routines and registry"
        ),
        ComplexityParameter(name="N", meaning="nodes of the unscoped derivation"),
        ComplexityParameter(
            name="B", meaning="total binding entries across the visited nodes"
        ),
    ),
    model=WORD_RAM_EXPECTED_HASHING,
    bounds=(
        ComplexityBound(
            phase=Phase.CONSTRUCTION,
            resource="time",
            expression="1 + P * log(1 + P) + V",
            status=_BUILD_OPTIMALITY,
        ),
        ComplexityBound(
            phase=Phase.CONSTRUCTION,
            resource="space",
            expression="1 + P + W",
            status=_BUILD_OPTIMALITY,
        ),
        ComplexityBound(
            phase=Phase.EXECUTION,
            resource="time",
            expression="N + B",
            status=_FOLD_OPTIMALITY,
        ),
        ComplexityBound(
            phase=Phase.EXECUTION,
            resource="space",
            expression="N + B",
            status=_FOLD_OPTIMALITY,
        ),
        ComplexityBound(
            phase=Phase.DIFFERENTIATION,
            resource="time",
            expression="N + B",
            status=_FOLD_OPTIMALITY,
        ),
        ComplexityBound(
            phase=Phase.DIFFERENTIATION,
            resource="space",
            expression="N + B",
            status=_FOLD_OPTIMALITY,
        ),
        ComplexityBound(
            phase=Phase.REFIT,
            resource="time",
            expression="N + B",
            status=_FOLD_OPTIMALITY,
        ),
        ComplexityBound(
            phase=Phase.REFIT,
            resource="space",
            expression="N + B",
            status=_FOLD_OPTIMALITY,
        ),
    ),
    conditions=(
        "construction includes declaration lowering and the first use of the "
        "registry and indexes; the built objects are reused",
        "indices and names fit in words and hash-table operations take "
        "expected time apart from structural key traversal",
        "the fold runs on a supplied closed derivation without scoped premises",
        "each rule and axiom operation does bounded scalar work, with bounded "
        "first-order reverse work and tape per operation",
        "a refit repeats this fold and its first reverse pass at fixed structure",
    ),
)
"""The cost of building a presentation and folding one unscoped derivation."""


# ---------------------------------------------------------------------------
# structural signatures


_SIGNATURE_PRESENTATIONS: WeakKeyDictionary[Signature, RulePresentation] = (
    WeakKeyDictionary()
)
"""The presentation of each signature, built once."""


def _sort_family(signature: Signature, sort: str) -> FamilyId:
    """The judgment form of an object sort of a signature.

    Parameters
    ----------
    signature : Signature
        The signature.
    sort : str
        The sort.

    Returns
    -------
    FamilyId
        Its identity.
    """
    return FamilyId.derive("signature", signature.name, "sort", sort)


def presentation_of(signature: Signature) -> RulePresentation:
    """The rule presentation of a structural signature.

    Each object sort is a judgment form without arguments. A constructor
    is a rule with no side condition: its object arguments are premises
    in order and its data and index arguments are value fields. An
    argument that binds variables is a premise with those variables as
    hypotheses, so each premise carries its own binding arity. The
    presentation is built once per signature.

    Parameters
    ----------
    signature : Signature
        A term signature.

    Returns
    -------
    RulePresentation
        Its presentation.

    Raises
    ------
    RuleError
        If the signature is graph shaped, or an argument binds a variable
        of a sort that is not an object sort.
    """
    known = _SIGNATURE_PRESENTATIONS.get(signature)
    if known is not None:
        return known
    if signature.vertex_kinds_t or signature.edge_kinds_t:
        raise RuleError(
            f"signature {signature.name!r} is graph shaped; a graph is not a term "
            "algebra and has no rule presentation here"
        )
    objects = [sort.name for sort in signature.sorts_t if sort.kind == "object"]

    def judgment(sort: str) -> Judgment:
        """The judgment of an object sort.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        Judgment
            Its judgment.
        """
        return Judgment(family=_sort_family(signature, sort))

    def split(domain: Sequence[str]) -> tuple[list[Premise], list[FieldDef]]:
        """Premises and value fields of a positional domain.

        Parameters
        ----------
        domain : Sequence of str
            The sorts of the positions.

        Returns
        -------
        tuple of list of Premise and list of FieldDef
            The premises of object positions and the fields of the others.
        """
        premises: list[Premise] = []
        values: list[FieldDef] = []
        for position, sort in enumerate(domain):
            if signature.sorts[sort].kind == "object":
                premises.append(Premise(judgment=judgment(sort)))
            else:
                values.append(
                    FieldDef(
                        name=f"value{position}", type=data_value_type(signature, sort)
                    )
                )
        return premises, values

    rules: list[Rule] = []
    for constructor in signature.constructors_t:
        premises, values = split(constructor.domain)
        hypotheses_at: list[tuple[Judgment, ...]] = []
        for position in range(constructor.arity):
            hypotheses = []
            for variable in constructor.bound_at(position):
                if variable.sort not in objects:
                    raise RuleError(
                        f"constructor {constructor.name!r} binds "
                        f"{variable.name!r} of sort {variable.sort!r}, which is "
                        "not an object sort"
                    )
                hypotheses.append(judgment(variable.sort))
            hypotheses_at.append(tuple(hypotheses))
        object_positions = [
            position
            for position, sort in enumerate(constructor.domain)
            if signature.sorts[sort].kind == "object"
        ]
        premises = [
            premise.with_(after=hypotheses_at[position])
            if hypotheses_at[position]
            else premise
            for premise, position in zip(premises, object_positions, strict=True)
        ]
        rules.append(
            Rule(
                id=ConstructorId.derive("signature", signature.name, constructor.name),
                name=constructor.name,
                premises=tuple(premises),
                conclusion=judgment(constructor.codomain),
                values=tuple(values),
            )
        )
    presentation = RulePresentation(
        id=PresentationId.derive("signature", signature.name),
        name=signature.name,
        judgments=tuple(
            JudgmentDecl(id=_sort_family(signature, sort), name=sort)
            for sort in objects
        ),
        rules=tuple(rules),
    )
    _SIGNATURE_PRESENTATIONS[signature] = presentation
    return presentation


# ---------------------------------------------------------------------------
# open derivations


class StructureError(RuleError):
    """A derivation uses its context in a way the structure does not admit."""


class OpenDerivation(QiecModel):
    """A derivation with open hypotheses: an arrow of the free multicategory.

    It derives its body's item from the items of its context, in order.
    Its holes refer to the context by de Bruijn index, counted from the
    innermost (last) item, and inside a premise with hypotheses the
    context is extended by them.

    Parameters
    ----------
    context : tuple of Item
        The hypotheses, outermost first.
    body : Derivation or Hole
        The derivation.
    """

    context: tuple[Item, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    body: Derivation | Hole = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def item(self) -> Item:
        """The item derived.

        Returns
        -------
        Item
            The body's item.
        """
        return self.body.item


class Equation(QiecModel):
    """An equation between two open derivations an interpretation may preserve.

    Parameters
    ----------
    law : Law
        The law the equation is an instance of.
    left : OpenDerivation
        One side.
    right : OpenDerivation
        The other side, with the same context and item.

    Raises
    ------
    didactic.api.ValidationError
        If the sides differ in context or item.
    """

    law: Law = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    left: OpenDerivation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: OpenDerivation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require one context and one item on both sides.

        Raises
        ------
        ValueError
            If they differ.
        """
        if self.left.context != self.right.context or self.left.item != self.right.item:
            raise ValueError("the two sides of an equation share context and item")


def identity_derivation(item: Item) -> OpenDerivation:
    """The identity arrow on an item: its own hypothesis.

    Parameters
    ----------
    item : Item
        The item.

    Returns
    -------
    OpenDerivation
        The derivation of the item from itself.
    """
    return OpenDerivation(context=(item,), body=Hole(index=0, item=item))


def extend_context[T](
    before: tuple[T, ...], context: tuple[T, ...], after: tuple[T, ...]
) -> tuple[T, ...]:
    """The context of a premise: its left hypotheses, the context, its right ones.

    Every operation on open derivations places a premise's hypotheses by
    this function or by the counts it implies, so the side of a
    hypothesis is decided in one place.

    Parameters
    ----------
    before : tuple
        The left block.
    context : tuple
        The enclosing context.
    after : tuple
        The right block.

    Returns
    -------
    tuple
        ``before + context + after``.
    """
    return (*before, *context, *after)


type Blocks = tuple[tuple[Item, ...], tuple[Item, ...]]
"""The left and right hypotheses of one premise."""


def _hypotheses(presentation: RulePresentation, node: Derivation) -> tuple[Blocks, ...]:
    """The hypotheses each premise of a node is derived under.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    node : Derivation
        The node.

    Returns
    -------
    tuple of Blocks
        One pair of left and right blocks per premise, each outermost
        first; empty for an axiom.

    Raises
    ------
    RuleError
        If the node's constructor is not in the presentation, or its
        number of premises is not the rule's.
    """
    rule = presentation.constructors_by_id.get(node.constructor)
    if rule is None:
        raise RuleError("a derivation names a rule of another presentation")
    if isinstance(rule, AxiomSlot):
        if node.premises:
            raise RuleError(f"axiom {rule.name!r} has no premises")
        return ()
    if len(node.premises) != len(rule.premises):
        raise RuleError(
            f"{rule.name!r} takes {len(rule.premises)} premises, got {len(node.premises)}"
        )
    binding = dict(node.binding)

    def items(block: tuple[Judgment, ...]) -> tuple[Item, ...]:
        """The items of a block of hypotheses at the node's binding.

        Parameters
        ----------
        block : tuple of Judgment
            The block.

        Returns
        -------
        tuple of Item
            Its items.
        """
        return tuple(
            Item(
                family=hypothesis.family,
                arguments=tuple(
                    evaluate_index(a, binding) for a in hypothesis.arguments
                ),
            )
            for hypothesis in block
        )

    return tuple(
        (items(premise.before), items(premise.after)) for premise in rule.premises
    )


def _counts(blocks: tuple[Blocks, ...], position: int) -> tuple[int, int]:
    """The numbers of left and right hypotheses of one premise.

    Parameters
    ----------
    blocks : tuple of Blocks
        The blocks of a node's premises, empty for an axiom.
    position : int
        The premise.

    Returns
    -------
    tuple of int and int
        The sizes of its left and right blocks.
    """
    if not blocks:
        return (0, 0)
    before, after = blocks[position]
    return (len(before), len(after))


def _map_holes(
    presentation: RulePresentation,
    body: ProofNode,
    outer: int,
    new_outer: int,
    replace: Callable[[int, int, int], ProofNode],
) -> ProofNode:
    """Replace the holes that refer to the outer context of a derivation.

    Inside the derivation the context is the outer one with ``left``
    hypotheses inserted at its left and ``right`` at its right, summed
    over the premises above. Holes count from the right, so a hole with
    index ``i`` is bound on the right when ``i < right``, refers to outer
    level ``outer - 1 - (i - right)`` when ``i < right + outer``, and is
    bound on the left otherwise. A right-bound hole is kept; an outer one
    becomes ``replace(level, left, right)``; a left-bound one moves past a
    new outer context of ``new_outer`` hypotheses.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation, for the hypotheses of each premise.
    body : Derivation or Hole
        The derivation.
    outer : int
        The length of its outer context.
    new_outer : int
        The length of the outer context after the replacement.
    replace : Callable[[int, int, int], Derivation or Hole]
        The replacement of an outer level, given the left and right
        hypotheses around it; it must be valid in a context of
        ``left + new_outer + right`` hypotheses.

    Returns
    -------
    Derivation or Hole
        The derivation with the outer holes replaced.

    Raises
    ------
    RuleError
        If a hole refers outside its context.
    """

    def mapped(hole: Hole, left: int, right: int) -> ProofNode:
        """One hole after the replacement.

        Parameters
        ----------
        hole : Hole
            The hole.
        left, right : int
            The hypotheses around the outer context at it.

        Returns
        -------
        Derivation or Hole
            The kept, replaced or moved hole.

        Raises
        ------
        RuleError
            If it lies outside its context.
        """
        if hole.index < right:
            return hole
        if hole.index < right + outer:
            return replace(outer - 1 - (hole.index - right), left, right)
        if hole.index < right + outer + left:
            return hole.with_(index=hole.index - outer + new_outer)
        raise RuleError(
            f"hole {hole.index} lies outside a context of {left + outer + right}"
        )

    if isinstance(body, Hole):
        return mapped(body, 0, 0)
    results: list[list[ProofNode]] = []
    frames: list[tuple[Derivation, int, int, tuple[Blocks, ...]]] = []
    frames.append((body, 0, 0, _hypotheses(presentation, body)))
    results.append([])
    finished: ProofNode | None = None
    while frames:
        node, left, right, blocks = frames[-1]
        done = results[-1]
        if len(done) == len(node.premises):
            frames.pop()
            results.pop()
            rebuilt = node.with_(premises=tuple(done))
            if results:
                results[-1].append(rebuilt)
            else:
                finished = rebuilt
            continue
        position = len(done)
        child = node.premises[position]
        before, after = _counts(blocks, position)
        inner_left, inner_right = left + before, right + after
        if isinstance(child, Hole):
            done.append(mapped(child, inner_left, inner_right))
            continue
        frames.append(
            (child, inner_left, inner_right, _hypotheses(presentation, child))
        )
        results.append([])
    assert finished is not None
    return finished


def _weaken(
    presentation: RulePresentation,
    body: ProofNode,
    outer: int,
    left: int,
    right: int,
) -> ProofNode:
    """A derivation moved into a context with hypotheses on both sides.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    body : Derivation or Hole
        The derivation.
    outer : int
        The length of its context.
    left, right : int
        The hypotheses added at the left and at the right.

    Returns
    -------
    Derivation or Hole
        The derivation in the context ``left + outer + right``.
    """
    if left == 0 and right == 0:
        return body
    items = _hole_items(presentation, body, outer)
    total = left + outer + right

    def shifted(level: int, inner_left: int, inner_right: int) -> Hole:
        """The hole of an outer level after the move.

        Parameters
        ----------
        level : int
            The level in the old context.
        inner_left, inner_right : int
            The hypotheses around it inside the derivation.

        Returns
        -------
        Hole
            The same variable, indexed in the larger context.
        """
        del inner_left
        return Hole(index=inner_right + total - 1 - (left + level), item=items[level])

    return _map_holes(presentation, body, outer, total, shifted)


def _hole_items(
    presentation: RulePresentation, body: ProofNode, outer: int
) -> dict[int, Item]:
    """The item each outer hole of a derivation assumes.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    body : Derivation or Hole
        The derivation.
    outer : int
        The length of its context.

    Returns
    -------
    dict of int to Item
        The item of each used outer level.

    Raises
    ------
    RuleError
        If two holes of one level assume different items.
    """
    items: dict[int, Item] = {}
    stack: list[tuple[ProofNode, int]] = [(body, 0)]
    while stack:
        node, right = stack.pop()
        if isinstance(node, Hole):
            if right <= node.index < right + outer:
                level = outer - 1 - (node.index - right)
                known = items.setdefault(level, node.item)
                if known != node.item:
                    raise RuleError(f"level {level} is assumed at two items")
            continue
        blocks = _hypotheses(presentation, node)
        for position, child in enumerate(node.premises):
            stack.append((child, right + _counts(blocks, position)[1]))
    return items


def compose_derivations(
    presentation: RulePresentation,
    outer: OpenDerivation,
    arguments: Sequence[OpenDerivation],
) -> OpenDerivation:
    """Plug derivations into the hypotheses of a derivation, in order.

    This is composition in the free colored nonsymmetric multicategory:
    hypothesis ``k`` of ``outer`` is replaced by ``arguments[k]``, and the
    contexts of the arguments are concatenated in order. It needs no
    structural rule.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    outer : OpenDerivation
        The derivation whose hypotheses are filled.
    arguments : Sequence of OpenDerivation
        One derivation per hypothesis, of its item.

    Returns
    -------
    OpenDerivation
        The composite.

    Raises
    ------
    RuleError
        If the number of arguments or the item of one differs.
    """
    if len(arguments) != len(outer.context):
        raise RuleError(
            f"{len(outer.context)} hypotheses take as many derivations, got "
            f"{len(arguments)}"
        )
    for position, (argument, item) in enumerate(
        zip(arguments, outer.context, strict=True)
    ):
        if argument.item != item:
            raise RuleError(f"argument {position} derives another item")
    context = tuple(item for argument in arguments for item in argument.context)
    offsets: list[int] = []
    start = 0
    for argument in arguments:
        offsets.append(start)
        start += len(argument.context)
    total = len(context)
    placed: list[ProofNode] = []
    for argument, offset in zip(arguments, offsets, strict=True):
        width = len(argument.context)
        items = argument.context

        def moved(
            level: int,
            left: int,
            right: int,
            offset: int = offset,
            items: tuple[Item, ...] = items,
        ) -> Hole:
            """A hole of an argument, placed in the concatenated context.

            Parameters
            ----------
            level : int
                Its level in the argument's context.
            left, right : int
                The argument's own hypotheses around it.
            offset : int
                Where the argument's context starts.
            items : tuple of Item
                The argument's context.

            Returns
            -------
            Hole
                The same hypothesis in the new context.
            """
            del left
            return Hole(index=right + total - 1 - (offset + level), item=items[level])

        placed.append(_map_holes(presentation, argument.body, width, total, moved))

    def filled(level: int, left: int, right: int) -> ProofNode:
        """The derivation that fills one hypothesis of ``outer``.

        Parameters
        ----------
        level : int
            The hypothesis.
        left, right : int
            The hypotheses of ``outer`` around it.

        Returns
        -------
        Derivation or Hole
            The argument, moved between those hypotheses.
        """
        return _weaken(presentation, placed[level], total, left, right)

    return OpenDerivation(
        context=context,
        body=_map_holes(presentation, outer.body, len(outer.context), total, filled),
    )


def substitute_hypotheses(
    presentation: RulePresentation,
    outer: OpenDerivation,
    arguments: Sequence[OpenDerivation],
    context: tuple[Item, ...],
) -> OpenDerivation:
    """Replace every hypothesis of a derivation by a derivation in one context.

    Unlike `compose_derivations`, every argument is in the same context, so a
    hypothesis used twice duplicates its argument and one unused drops
    it. Whether that is licensed is a question for `required_structure`.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    outer : OpenDerivation
        The derivation.
    arguments : Sequence of OpenDerivation
        One derivation per hypothesis, each in ``context``.
    context : tuple of Item
        The shared context.

    Returns
    -------
    OpenDerivation
        The substituted derivation.

    Raises
    ------
    RuleError
        If the number, items or contexts of the arguments differ.
    """
    if len(arguments) != len(outer.context):
        raise RuleError("one derivation per hypothesis")
    for position, (argument, item) in enumerate(
        zip(arguments, outer.context, strict=True)
    ):
        if argument.item != item or argument.context != context:
            raise RuleError(f"argument {position} has another item or context")
    width = len(context)

    def filled(level: int, left: int, right: int) -> ProofNode:
        """The argument of one hypothesis, between the inner hypotheses.

        Parameters
        ----------
        level : int
            The hypothesis.
        left, right : int
            The hypotheses around it.

        Returns
        -------
        Derivation or Hole
            The argument.
        """
        return _weaken(presentation, arguments[level].body, width, left, right)

    return OpenDerivation(
        context=context,
        body=_map_holes(presentation, outer.body, len(outer.context), width, filled),
    )


def rename_hypotheses(
    presentation: RulePresentation,
    derivation: OpenDerivation,
    targets: Sequence[int],
    context: tuple[Item, ...],
) -> OpenDerivation:
    """Move each hypothesis of a derivation to a position of a new context.

    An injective, order-keeping renaming is a weakening; a permutation is
    an exchange; a renaming that sends two hypotheses to one is a
    contraction. The result says which rules it uses through
    `required_structure`.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    derivation : OpenDerivation
        The derivation.
    targets : Sequence of int
        The new level of each old level.
    context : tuple of Item
        The new context.

    Returns
    -------
    OpenDerivation
        The renamed derivation.

    Raises
    ------
    RuleError
        If a target is outside the new context or holds another item.
    """
    if len(targets) != len(derivation.context):
        raise RuleError("one target per hypothesis")
    for level, target in enumerate(targets):
        if (
            not 0 <= target < len(context)
            or context[target] != derivation.context[level]
        ):
            raise RuleError(f"hypothesis {level} goes to a position of another item")
    width = len(context)

    def moved(level: int, left: int, right: int) -> Hole:
        """The hole of an old level in the new context.

        Parameters
        ----------
        level : int
            The old level.
        left, right : int
            The hypotheses around it.

        Returns
        -------
        Hole
            The renamed hole.
        """
        del left
        return Hole(
            index=right + width - 1 - targets[level], item=context[targets[level]]
        )

    return OpenDerivation(
        context=context,
        body=_map_holes(
            presentation, derivation.body, len(derivation.context), width, moved
        ),
    )


def required_structure(
    presentation: RulePresentation, derivation: OpenDerivation
) -> ContextStructure:
    """The structural rules a derivation uses.

    In every scope (the derivation's context, and each premise with
    hypotheses) the uses of visible hypotheses, read left to right, are
    compared with the scope's context in order: a use out of order needs
    exchange, a hypothesis of the scope not used needs weakening, and one
    used twice needs contraction.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    derivation : OpenDerivation
        The derivation.

    Returns
    -------
    ContextStructure
        The least structure that admits it.
    """
    exchange = weakening = contraction = False

    def scope(
        body: ProofNode, width: int, own: set[int], start: int, outer: int
    ) -> list[int]:
        """Check one scope and return the uses of its enclosing context.

        Parameters
        ----------
        body : Derivation or Hole
            The derivation of the scope.
        width : int
            The length of the scope's context.
        own : set of int
            The positions this scope binds.
        start : int
            Where the enclosing context begins in the scope's.
        outer : int
            The length of the enclosing context.

        Returns
        -------
        list of int
            The uses of positions of the enclosing context, in order.
        """
        nonlocal exchange, weakening, contraction
        uses = _uses(body, width)
        if any(later < earlier for earlier, later in itertools.pairwise(uses)):
            exchange = True
        counts = Counter(position for position in uses if position in own)
        if any(counts[position] == 0 for position in own):
            weakening = True
        if any(count > 1 for count in counts.values()):
            contraction = True
        return [p - start for p in uses if start <= p < start + outer]

    def _uses(body: ProofNode, width: int) -> list[int]:
        """The positions used in a scope, in order, after checking inner scopes.

        Parameters
        ----------
        body : Derivation or Hole
            The derivation.
        width : int
            The length of its context.

        Returns
        -------
        list of int
            The positions of the scope's context used, left to right.
        """
        if isinstance(body, Hole):
            return [width - 1 - body.index]
        found: list[int] = []
        blocks = _hypotheses(presentation, body)
        for position, child in enumerate(body.premises):
            before, after = _counts(blocks, position)
            if before or after:
                inner = before + width + after
                own = set(range(before)) | set(range(before + width, inner))
                found.extend(scope(child, inner, own, before, width))
            else:
                found.extend(_uses(child, width))
        return found

    width = len(derivation.context)
    scope(derivation.body, width, set(range(width)), 0, width)
    return ContextStructure(
        exchange=exchange, weakening=weakening, contraction=contraction
    )


def check_structure(presentation: RulePresentation, derivation: OpenDerivation) -> None:
    """Refuse a derivation that uses a structural rule the presentation lacks.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    derivation : OpenDerivation
        The derivation.

    Raises
    ------
    StructureError
        Naming each rule used and not admitted.
    """
    required = required_structure(presentation, derivation)
    missing = [
        name
        for name in ("exchange", "weakening", "contraction")
        if getattr(required, name) and not getattr(presentation.structure, name)
    ]
    if missing:
        raise StructureError(
            f"the derivation uses {', '.join(missing)}, which "
            f"{presentation.name!r} does not admit"
        )


def _static(value: Ground, sort: IndexSort) -> IndexTerm:
    """The static index term of a ground value.

    Parameters
    ----------
    value : Ground
        The value.
    sort : IndexSort
        Its sort.

    Returns
    -------
    IndexTerm
        A literal for a number, a string or a nullary constructor, an
        application otherwise.

    Raises
    ------
    RuleError
        If the value does not fit the sort.
    """
    text = ground_text(value)
    if isinstance(sort, TextSort):
        if text is None:
            raise RuleError(f"{value!r} is not a string")
        return IndexLiteral(value=text, sort=sort)
    if isinstance(value, tuple):
        if not isinstance(sort, UserIndexSort) or not value:
            raise RuleError(f"{value!r} is not a constructor application")
        name = value[0]
        assert isinstance(name, str)
        try:
            sorts = sort.argument_sorts(name, len(value) - 1)
        except ValueError as error:
            raise RuleError(str(error)) from error
        return IndexConstructor(
            name=name,
            arguments=tuple(
                _static(item, field)
                for item, field in zip(value[1:], sorts, strict=True)
            ),
            sort=sort,
        )
    return IndexLiteral(value=value, sort=sort)


def _item_type(presentation: RulePresentation, item: Item) -> TypeApplication:
    """The QIEC type of the proofs of an item.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    item : Item
        The item.

    Returns
    -------
    TypeApplication
        The family applied to the item's arguments as static terms.

    Raises
    ------
    RuleError
        If the item's form is unknown or its arguments do not fit.
    """
    form = presentation.judgments_by_id.get(item.family)
    if form is None or len(form.indices) != len(item.arguments):
        raise RuleError("an item does not fit its judgment form")
    arguments: list[IndexTerm] = []
    for binder, value in zip(form.indices, item.arguments, strict=True):
        assert isinstance(binder, IndexBinder)
        arguments.append(_static(value, binder.sort))
    return _judgment_type(
        Judgment(family=item.family, arguments=tuple(arguments)),
        presentation.judgments_by_id,
    )


def check_derivation(
    presentation: RulePresentation, derivation: OpenDerivation
) -> None:
    """Check a derivation with the QIEC checker.

    Each node becomes a QIEC constructor value of its rule, with the
    rule's telescope instantiated at the node's binding, its premises as
    fields, and its values as literals; each hypothesis becomes a local of
    its item's type. `quivers.qiec.checking.infer_value` then checks that
    every field has the type the rule gives it and that the node has its
    item's type. A premise with hypotheses is checked as its own value in
    the context extended by them, and stands for a local of its type in
    its parent, since QIEC has no function values.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    derivation : OpenDerivation
        The derivation.

    Raises
    ------
    RuleError
        If a node names another presentation's rule, a hole assumes an
        item other than its context's, or the checker refuses it.
    """
    hypotheses: list[Local] = []

    def local(item: Item) -> Local:
        """A fresh local of an item's proof type.

        Parameters
        ----------
        item : Item
            The item.

        Returns
        -------
        Local
            The local, named by its number, and recorded.
        """
        made = Local(
            name=f"hypothesis{len(hypotheses)}", type=_item_type(presentation, item)
        )
        hypotheses.append(made)
        return made

    context_locals = tuple(local(item) for item in derivation.context)
    pending: list[tuple[ProofNode, tuple[Local, ...], Item]] = [
        (derivation.body, context_locals, derivation.item)
    ]
    while pending:
        body, scope, item = pending.pop()
        placeholders: list[Local] = []
        value = _lower_value(
            presentation, body, scope, pending, local, hypotheses, placeholders
        )
        _check_lowered_proof(presentation, value, item, (*scope, *placeholders))


def closed_derivation_value(
    presentation: RulePresentation, derivation: Derivation
) -> ConstructorValue:
    """Give a closed derivation's checked proof value to an ordinary QIEC call.

    The value has exactly the source rule constructors, index arguments,
    ordered premises, and data fields. Axiom occurrence identities and
    weights remain in the derivation or forest that supplied the value.
    Encoding several derivations does not combine their weights.

    Parameters
    ----------
    presentation
        The unconditional rule presentation containing the proof declarations.
    derivation
        A closed proof in that presentation.

    Returns
    -------
    ConstructorValue
        A value of the proved judgment's exact indexed family type. Its
        consuming module needs the declarations of the same presentation.

    Raises
    ------
    RuleError
        If the presentation requires side conditions or proof equations,
        the proof uses holes or scoped premises, or a proof field is ill typed.
    """
    if presentation.conditions or presentation.equations:
        raise RuleError(
            "closed proof values require unconditional syntax without equations"
        )

    frames: list[
        tuple[
            Derivation,
            Rule | AxiomSlot,
            tuple[IndexTerm, ...],
            tuple[Blocks, ...],
            list[Value],
        ]
    ] = []
    node: ProofNode = derivation
    while True:
        if isinstance(node, Hole):
            raise RuleError(f"hole {node.index} lies outside its context")
        rule, _, static = _proof_arguments(presentation, node)
        frames.append((node, rule, static, _hypotheses(presentation, node), []))
        while frames:
            current, rule, static, blocks, fields = frames[-1]
            position = len(fields)
            if position < len(current.premises):
                if blocks and any(blocks[position]):
                    raise RuleError(
                        "a closed proof value cannot encode a premise under hypotheses"
                    )
                node = current.premises[position]
                break
            value = _proof_constructor(presentation, current, rule, static, fields)
            frames.pop()
            if not frames:
                _check_lowered_proof(presentation, value, derivation.item, ())
                return value
            frames[-1][-1].append(value)


def _check_lowered_proof(
    presentation: RulePresentation, value: Value, item: Item, locals_: tuple[Local, ...]
) -> None:
    """Check the ordinary constructor value against the claimed judgment.

    Parameters
    ----------
    presentation
        The rule declarations against which to check the value.
    value
        The proof or hypothesis as a QIEC value.
    item
        The item's claimed judgment family and indices.
    locals_
        The hypotheses and checked placeholders in scope.

    Raises
    ------
    RuleError
        If the kernel refuses the value or it has a different judgment type.
    """
    context = CheckContext()
    for entry in locals_:
        context = context.extend(entry)
    try:
        found = infer_value(value, presentation.registry, context)
    except KernelError as error:
        raise RuleError(f"the QIEC checker refuses the derivation: {error}") from error
    if found != _item_type(presentation, item):
        raise RuleError("a derivation does not have its item's type")


def _lower_value(
    presentation: RulePresentation,
    body: ProofNode,
    scope: tuple[Local, ...],
    pending: list[tuple[ProofNode, tuple[Local, ...], Item]],
    local: Callable[[Item], Local],
    hypotheses: list[Local],
    placeholders: list[Local],
) -> Value:
    """A derivation as a QIEC value in a scope of hypothesis locals.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    body : Derivation or Hole
        The derivation.
    scope : tuple of Local
        The locals of its context, outermost first.
    pending : list
        Scoped premises to check later, appended to.
    local : Callable[[Item], Local]
        Makes the local of a new hypothesis.
    hypotheses : list of Local
        Every local made so far, appended to.
    placeholders : list of Local
        The locals that stand for scoped premises, appended to; they are
        in scope of the value but not of its holes.

    Returns
    -------
    Value
        The QIEC value.

    Raises
    ------
    RuleError
        If a hole is out of scope or assumes another item.
    """
    if isinstance(body, Hole):
        if body.index >= len(scope):
            raise RuleError(f"hole {body.index} lies outside its context")
        entry = scope[len(scope) - 1 - body.index]
        if entry.type != _item_type(presentation, body.item):
            raise RuleError("a hole assumes another item than its context holds")
        return Var(local=entry)
    rule, binding, static = _proof_arguments(presentation, body)
    fields: list[Value] = []
    blocks = _hypotheses(presentation, body)
    for position, child in enumerate(body.premises):
        before, after = blocks[position] if blocks else ((), ())
        if not before and not after:
            fields.append(
                _lower_value(
                    presentation, child, scope, pending, local, hypotheses, placeholders
                )
            )
            continue
        premise = rule.premises[position] if isinstance(rule, Rule) else None
        assert premise is not None
        target = Item(
            family=premise.judgment.family,
            arguments=tuple(
                evaluate_index(a, binding) for a in premise.judgment.arguments
            ),
        )
        left = tuple(local(item) for item in before)
        right = tuple(local(item) for item in after)
        pending.append((child, extend_context(left, scope, right), target))
        placeholder = local(target)
        placeholders.append(placeholder)
        fields.append(Var(local=placeholder))
    return _proof_constructor(presentation, body, rule, static, fields)


def _proof_arguments(
    presentation: RulePresentation, body: Derivation
) -> tuple[Rule | AxiomSlot, dict[str, Ground], tuple[IndexTerm, ...]]:
    """Resolve the derivation's exact constructor and telescope arguments.

    Parameters
    ----------
    presentation
        The proof declarations in scope.
    body
        The derivation occurrence.

    Returns
    -------
    tuple
        The constructor declaration, ground binding, and typed arguments in
        telescope order.

    Raises
    ------
    RuleError
        If the constructor belongs to another presentation or a telescope
        variable is unbound or has the wrong sort.
    """
    rule = presentation.constructors_by_id.get(body.constructor)
    if rule is None:
        raise RuleError("a derivation names a rule of another presentation")
    binding = dict(body.binding)
    static: list[IndexTerm] = []
    for binder in rule.telescope:
        assert isinstance(binder, IndexBinder)
        if binder.name not in binding:
            raise RuleError(f"{rule.name!r} leaves {binder.name!r} unbound")
        static.append(_static(binding[binder.name], binder.sort))
    return rule, binding, tuple(static)


def _proof_constructor(
    presentation: RulePresentation,
    body: Derivation,
    rule: Rule | AxiomSlot,
    static: tuple[IndexTerm, ...],
    premises: list[Value],
) -> ConstructorValue:
    """Finish the proof constructor after its ordered premises are lowered.

    Parameters
    ----------
    presentation
        The proof declarations in scope.
    body
        The derivation occurrence.
    rule
        Its resolved rule or axiom slot.
    static
        Its typed telescope arguments.
    premises
        Its lowered premise values, in rule order.

    Returns
    -------
    ConstructorValue
        The ordinary constructor value with its claimed indexed result type.

    Raises
    ------
    RuleError
        If the occurrence carries the wrong number of data fields.
    """
    if len(body.values) != len(rule.values):
        raise RuleError(f"{rule.name!r} carries {len(rule.values)} values")
    return ConstructorValue(
        constructor=rule.id,
        static_arguments=static,
        fields=(
            *premises,
            *(
                LiteralValue(value=value, type=field.type)
                for value, field in zip(body.values, rule.values, strict=True)
            ),
        ),
        result_type=_item_type(presentation, body.item),
    )


def term_derivation(
    signature: Signature, term: Term, context: tuple[str, ...] = ()
) -> OpenDerivation:
    """The derivation of a structural term in its signature's presentation.

    A constructor node is a rule application, its data and index
    arguments are values, and a bound variable is a hole.

    Parameters
    ----------
    signature : Signature
        The signature.
    term : Term
        The term.
    context : tuple of str
        The sorts of its free variables, outermost first.

    Returns
    -------
    OpenDerivation
        The derivation, in the context of the free variables.

    Raises
    ------
    RuleError
        If the term does not fit its signature.
    """
    rules = {rule.name: rule.id for rule in presentation_of(signature).rules}

    def item(sort: str) -> Item:
        """The item of an object sort.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        Item
            The item.
        """
        return Item(family=_sort_family(signature, sort))

    frames: list[
        tuple[
            Term, tuple[str, ...], str, list[ProofNode], list[str | int | float | bool]
        ]
    ] = []
    finished: ProofNode | None = None

    def deliver(node: ProofNode) -> None:
        """Hand a finished node to its parent.

        Parameters
        ----------
        node : Derivation or Hole
            The node.
        """
        nonlocal finished
        if frames:
            frames[-1][3].append(node)
        else:
            finished = node

    def enter(node: Term, scope: tuple[str, ...], sort: str) -> None:
        """Start a node, or finish a variable at once.

        Parameters
        ----------
        node : Term
            The node.
        scope : tuple of str
            The sorts of the variables in scope, outermost first.
        sort : str
            The sort the node must have.

        Raises
        ------
        RuleError
            If a variable is out of scope or of another sort.
        """
        if node.op == "BoundVar":
            index = node.args[0]
            assert isinstance(index, int)
            if index >= len(scope) or scope[len(scope) - 1 - index] != sort:
                raise RuleError(f"variable {index} is out of scope or of another sort")
            deliver(Hole(index=index, item=item(sort)))
            return
        if signature.codomain_of(node.op) != sort:
            raise RuleError(f"{node.op!r} does not produce sort {sort!r}")
        frames.append((node, scope, sort, [], []))

    enter(term, context, _sort_of_root(signature, term, context))
    while frames:
        node, scope, sort, premises, values = frames[-1]
        domain = signature.domain_of(node.op)
        position = len(premises) + len(values)
        if position == len(node.args):
            frames.pop()
            deliver(
                Derivation(
                    constructor=rules[node.op],
                    item=item(sort),
                    values=tuple(values),
                    premises=tuple(premises),
                )
            )
            continue
        argument = node.args[position]
        argument_sort = domain[position]
        inner = scope + tuple(
            variable.sort
            for variable in signature.constructor(node.op).bound_at(position)
        )
        if signature.sorts[argument_sort].kind == "object":
            if not isinstance(argument, Term):
                raise RuleError(f"{node.op!r} takes a term at position {position}")
            enter(argument, inner, argument_sort)
        else:
            if isinstance(argument, Term) or isinstance(argument, bytes):
                raise RuleError(f"{node.op!r} takes a value at position {position}")
            values.append(argument)
    assert finished is not None
    return OpenDerivation(context=tuple(item(sort) for sort in context), body=finished)


def _sort_of_root(signature: Signature, term: Term, context: tuple[str, ...]) -> str:
    """The sort of a term's root.

    Parameters
    ----------
    signature : Signature
        The signature.
    term : Term
        The term.
    context : tuple of str
        The sorts of its free variables.

    Returns
    -------
    str
        The sort.

    Raises
    ------
    RuleError
        If a root variable is out of scope.
    """
    if term.op == "BoundVar":
        index = term.args[0]
        assert isinstance(index, int)
        if index >= len(context):
            raise RuleError(f"variable {index} is out of scope")
        return context[len(context) - 1 - index]
    return signature.codomain_of(term.op)


# ---------------------------------------------------------------------------
# interpretations


class InterpretationDecl(QiecModel):
    """A serializable interpretation: a QIEC computation per rule and slot.

    Parameters
    ----------
    id : InterpretationId
        Its identity.
    presentation : PresentationId
        The presentation it interprets.
    operations : tuple of tuple of ConstructorId and ComputationId
        The computation of each rule and slot.
    preserves : tuple of LawClaim
        The equations of the presentation it claims to preserve, each with
        its evidence.
    """

    id: InterpretationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    presentation: PresentationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    operations: tuple[tuple[ConstructorId, ComputationId], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    preserves: tuple[LawClaim, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class Scoped[B](ValueModel):
    """The value of a premise derived under hypotheses.

    It is a function of the hypotheses' values, the premise's left block
    then its right block, each outermost first: the context-indexed
    reading of a premise. Calling it folds the premise
    with them bound.

    Parameters
    ----------
    apply : Callable[[tuple of B], B]
        The function.
    """

    apply: Callable[[tuple[B, ...]], B] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def __call__[V](self: Scoped[V], hypotheses: tuple[V, ...]) -> V:
        """Fold the premise with values for its hypotheses.

        Parameters
        ----------
        hypotheses : tuple of V
            Their values, outermost first.

        Returns
        -------
        V
            The premise's value.
        """
        return self.apply(hypotheses)


type PremiseValue[B] = B | Scoped[B]
"""The value an operation receives for one premise."""

type Operation[B] = Callable[[Derivation, tuple[PremiseValue[B], ...]], B]
"""The value of a rule application from its derivation node and the
values of its premises, in premise order."""


class HostInterpretation[B](ValueModel):
    """An interpretation by host functions, one per rule and slot.

    A premise without hypotheses reaches its rule's operation as a value;
    a premise with hypotheses reaches it as a function from the values of
    the hypotheses, so a binder decides what its variables stand for.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    operations : Mapping[ConstructorId, Operation]
        The operation of each rule and axiom slot. An axiom's operation
        receives no premise values.
    """

    presentation: RulePresentation = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    operations: Mapping[ConstructorId, Operation[B]] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require exactly one operation per rule and slot.

        Raises
        ------
        ValueError
            If one is missing or an extra one names nothing.
        """
        expected = set(self.presentation.constructors_by_id)
        if set(self.operations) != expected:
            raise ValueError("an interpretation has one operation per rule and slot")

    def fold[V](self: HostInterpretation[V], derivation: Derivation) -> V:
        """The value of a closed derivation: the unique map out of the initial algebra.

        Parameters
        ----------
        derivation : Derivation
            The derivation.

        Returns
        -------
        V
            Its value.
        """
        return self.fold_open(OpenDerivation(body=derivation), ())

    def fold_open[V](
        self: HostInterpretation[V],
        derivation: OpenDerivation,
        environment: tuple[V, ...],
    ) -> V:
        """The value of an open derivation at values of its hypotheses.

        The cost is one operation per node; the traversal uses an explicit
        stack, and a premise under hypotheses is folded when its rule's
        operation applies it.

        Parameters
        ----------
        derivation : OpenDerivation
            The derivation.
        environment : tuple of V
            A value per hypothesis of its context, outermost first.

        Returns
        -------
        V
            Its value.

        Raises
        ------
        RuleError
            If the environment does not match the context, or a hole lies
            outside it.
        """
        if len(environment) != len(derivation.context):
            raise RuleError("one value per hypothesis")
        return self._evaluate(derivation.body, environment)

    def _evaluate[V](
        self: HostInterpretation[V], body: ProofNode, environment: tuple[V, ...]
    ) -> V:
        """Fold a derivation in an environment.

        Parameters
        ----------
        body : Derivation or Hole
            The derivation.
        environment : tuple of V
            The values of its context, outermost first.

        Returns
        -------
        V
            Its value.

        Raises
        ------
        RuleError
            If a hole lies outside the environment.
        """
        if isinstance(body, Hole):
            return _lookup(environment, body.index)
        presentation = self.presentation
        frames: list[tuple[Derivation, tuple[Blocks, ...]]] = []
        built: list[list[PremiseValue[V]]] = []
        result: V | None = None
        frames.append((body, _hypotheses(presentation, body)))
        built.append([])
        while frames:
            node, widths = frames[-1]
            done = built[-1]
            if len(done) == len(node.premises):
                frames.pop()
                built.pop()
                value = self.operations[node.constructor](node, tuple(done))
                if built:
                    built[-1].append(value)
                else:
                    result = value
                continue
            child = node.premises[len(done)]
            before, after = _counts(widths, len(done))
            if before or after:
                done.append(_scoped(self, child, environment, before))
            elif isinstance(child, Hole):
                done.append(_lookup(environment, child.index))
            else:
                frames.append((child, _hypotheses(presentation, child)))
                built.append([])
        assert result is not None
        return result


def closed_values[V](values: tuple[PremiseValue[V], ...]) -> tuple[V, ...]:
    """The values of premises that have no hypotheses.

    Parameters
    ----------
    values : tuple of PremiseValue
        What an operation received.

    Returns
    -------
    tuple of V
        The same values.

    Raises
    ------
    RuleError
        If a premise is scoped under hypotheses.
    """
    found: list[V] = []
    for value in values:
        if isinstance(value, Scoped):
            raise RuleError("a premise under hypotheses is a function, not a value")
        found.append(value)
    return tuple(found)


def _lookup[V](environment: tuple[V, ...], index: int) -> V:
    """The value of a hypothesis by de Bruijn index.

    Parameters
    ----------
    environment : tuple of V
        The values, outermost first.
    index : int
        The index, from the innermost.

    Returns
    -------
    V
        The value.

    Raises
    ------
    RuleError
        If the index lies outside the environment.
    """
    if index >= len(environment):
        raise RuleError(f"hole {index} lies outside a context of {len(environment)}")
    return environment[len(environment) - 1 - index]


def _scoped[V](
    interpretation: HostInterpretation[V],
    child: ProofNode,
    environment: tuple[V, ...],
    before: int,
) -> Scoped[V]:
    """The value of a premise under hypotheses, as a function of theirs.

    Parameters
    ----------
    interpretation : HostInterpretation
        The interpretation.
    child : Derivation or Hole
        The premise's derivation.
    environment : tuple of V
        The values of the enclosing context.
    before : int
        How many of the hypotheses are on the left.

    Returns
    -------
    Scoped
        The function from the hypotheses' values, the left block then the
        right block, to the premise's value.
    """

    def apply(hypotheses: tuple[V, ...]) -> V:
        """Fold the premise with its hypotheses bound.

        Parameters
        ----------
        hypotheses : tuple of V
            Their values: the left block, then the right block, each
            outermost first.

        Returns
        -------
        V
            The premise's value.
        """
        context = extend_context(hypotheses[:before], environment, hypotheses[before:])
        return interpretation._evaluate(child, context)

    return Scoped(apply=apply)


class EquationFails(RuleError):
    """An interpretation gives the two sides of an equation different values."""


def check_equation[V](
    interpretation: HostInterpretation[V],
    equation: Equation,
    environments: Sequence[tuple[V, ...]],
    equal: Callable[[V, V], bool],
    *,
    subject: ClaimSubject,
    check: str,
    domain: str,
) -> LawClaim:
    """Test whether an interpretation preserves an equation.

    Both sides are folded at every environment. A test on finitely many
    environments can refute preservation and cannot establish it, so the
    claim it returns is tested, never proved.

    Parameters
    ----------
    interpretation : HostInterpretation
        The interpretation.
    equation : Equation
        The equation.
    environments : Sequence of tuple of V
        Values of the context to try.
    equal : Callable[[V, V], bool]
        Equality of values.
    subject : ClaimSubject
        The interpretation, as the claim names it.
    check : str
        The test that runs this.
    domain : str
        Where the environments come from.

    Returns
    -------
    LawClaim
        The tested claim that the interpretation preserves the equation's law.

    Raises
    ------
    EquationFails
        With the first environment at which the sides differ.
    ValueError
        If no environment is given.
    """
    if not environments:
        raise ValueError("a test of an equation needs an environment")
    for environment in environments:
        left = interpretation.fold_open(equation.left, environment)
        right = interpretation.fold_open(equation.right, environment)
        if not equal(left, right):
            raise EquationFails(
                f"{equation.law.name!r} fails at {environment!r}: {left!r} and {right!r}"
            )
    return LawClaim(
        law=equation.law,
        subject=subject,
        evidence=Tested(check=check, cases=len(environments), domain=domain),
    )


# ---------------------------------------------------------------------------
# the finite reference interpretation


class CyclicDerivations(RuleError):
    """A goal has infinitely many derivations and no height bound was given."""


class ReferenceInterpretation:
    """Every derivation of a small system, listed explicitly.

    This is an oracle: it grounds every rule against every item, lists
    every derivation of a goal, and folds each one. Its cost is
    exponential in general. Executors are planned from the presentation's
    analysis and checked against this.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation.
    axioms : Sequence of AxiomOccurrence
        The input occurrences.
    item_limit : int
        The most items it may derive before refusing.
    """

    def __init__(
        self,
        presentation: RulePresentation,
        axioms: Sequence[AxiomOccurrence],
        *,
        item_limit: int = 10_000,
    ) -> None:
        self.presentation = presentation
        self.axioms = tuple(axioms)
        self.items = ItemTable(presentation.quotient, presentation)
        self.item_limit = item_limit
        self._leaves: dict[Item, list[Derivation]] = {}
        self._instances: dict[Item, list[tuple[Rule, Binding, tuple[Item, ...]]]] = {}
        if any(
            premise.hypotheses
            for rule in presentation.rules
            for premise in rule.premises
        ):
            raise RuleError(
                "the reference interpretation lists closed derivations; a premise "
                "with hypotheses is derived open, by an open derivation"
            )
        self._ground()

    def _axiom(self, occurrence: AxiomOccurrence) -> Derivation:
        """The derivation of one input occurrence.

        Parameters
        ----------
        occurrence : AxiomOccurrence
            The occurrence.

        Returns
        -------
        Derivation
            A leaf.

        Raises
        ------
        RuleError
            If the occurrence names no slot of the presentation.
        """
        slot = self.presentation.constructors_by_id.get(occurrence.slot)
        if not isinstance(slot, AxiomSlot):
            raise RuleError("an axiom occurrence names no slot of the presentation")
        binding = dict(occurrence.binding)
        arguments = tuple(
            evaluate_index(item, binding) for item in slot.judgment.arguments
        )
        item = self.items.intern(slot.judgment.family, arguments)
        return Derivation(
            constructor=slot.id,
            item=item,
            binding=occurrence.binding,
            values=occurrence.values,
            occurrence=occurrence.occurrence,
        )

    def _ground(self) -> None:
        """Derive every item and every grounded rule instance.

        Raises
        ------
        RuleError
            If more items than the limit are derived.
        """
        known: list[Item] = []
        seen: set[Item] = set()
        for occurrence in self.axioms:
            leaf = self._axiom(occurrence)
            self._leaves.setdefault(leaf.item, []).append(leaf)
            if leaf.item not in seen:
                seen.add(leaf.item)
                known.append(leaf.item)
        instances: set[tuple[ConstructorId, tuple[Item, ...]]] = set()
        changed = True
        while changed:
            changed = False
            by_family: dict[FamilyId, list[Item]] = {}
            for item in known:
                by_family.setdefault(item.family, []).append(item)
            for rule in self.presentation.rules:
                pools = [by_family.get(p.judgment.family, []) for p in rule.premises]
                for premises in itertools.product(*pools):
                    key = (rule.id, tuple(premises))
                    if key in instances:
                        continue
                    instances.add(key)
                    for binding in self._bind(rule, premises):
                        arguments = tuple(
                            evaluate_index(item, binding)
                            for item in rule.conclusion.arguments
                        )
                        conclusion = self.items.intern(
                            rule.conclusion.family, arguments
                        )
                        self._instances.setdefault(conclusion, []).append(
                            (rule, binding, tuple(premises))
                        )
                        if conclusion not in seen:
                            seen.add(conclusion)
                            known.append(conclusion)
                            changed = True
                            if len(known) > self.item_limit:
                                raise RuleError(
                                    "the system derives more than "
                                    f"{self.item_limit} items"
                                )

    def _bind(self, rule: Rule, premises: Sequence[Item]) -> list[Binding]:
        """Match a rule's premises against items, in order, and check it.

        Parameters
        ----------
        rule : Rule
            The rule.
        premises : Sequence of Item
            One item per premise.

        Returns
        -------
        list of Binding
            One binding per instance whose side condition holds: at most
            one without structural laws, and one per combination of
            distinct premise matches under them.
        """
        quotient = self.presentation.quotient
        bindings: list[Binding] = [{}]
        for premise, item in zip(rule.premises, premises, strict=True):
            bindings = [
                extended
                for binding in bindings
                for extended, _ in judgment_matches(
                    quotient, premise.judgment, item, binding, premise=True
                )
            ]
        bindings = [
            extended
            for binding in bindings
            if (extended := self._viewed(rule, binding)) is not None
        ]
        bindings = [binding for binding in bindings if scopes_hold(rule, binding)]
        if rule.side_condition is None:
            return bindings
        return [binding for binding in bindings if self._holds(rule, binding)]

    def _viewed(self, rule: Rule, binding: Binding) -> Binding | None:
        """Extend a binding by what a rule's views match, evaluated afresh.

        Parameters
        ----------
        rule : Rule
            The rule.
        binding : Binding
            The variables its premises bind.

        Returns
        -------
        Binding or None
            The extended binding, or None when an image does not match its
            pattern.
        """
        from quivers.qiec._deduction_guards import view_image

        found = dict(binding)
        for view in rule.views:
            computation = self.presentation.view_computation(view)
            image = view_image(
                self.presentation,
                computation,
                tuple(found[name] for name in view.arguments),
            )
            if not match_image(view.pattern, image, found):
                return None
        return found

    def _holds(self, rule: Rule, binding: Binding) -> bool:
        """Evaluate a rule's side condition by the QIEC evaluator.

        Parameters
        ----------
        rule : Rule
            The rule.
        binding : Binding
            The values of its variables.

        Returns
        -------
        bool
            Whether the condition holds.

        Raises
        ------
        RuleError
            If the condition reads a value field, which a rule instance
            found by grounding does not have.
        """
        from quivers.qiec._deduction_guards import _matched_value

        condition = rule.side_condition
        assert condition is not None
        computation = next(
            item
            for item in self.presentation.conditions
            if item.id == condition.computation
        )
        environment = {}
        for name, parameter in zip(
            condition.arguments, computation.parameters, strict=True
        ):
            if name not in binding:
                raise RuleError(
                    f"the side condition of {rule.name!r} reads the value {name!r}, "
                    "which grounding does not give"
                )
            environment[parameter] = _matched_value(
                computation, rule, name, parameter, binding[name]
            )
        return bool(
            self.presentation.guard_evaluator().evaluate(computation.body, environment)
        )

    def item(self, family: FamilyId, arguments: tuple[Ground, ...]) -> Item:
        """The interned item of a family with arguments.

        Parameters
        ----------
        family : FamilyId
            The judgment form.
        arguments : tuple of Ground
            The arguments.

        Returns
        -------
        Item
            The item.
        """
        return self.items.intern(family, arguments)

    def observe[N: (Fraction, float)](
        self,
        goal: Item,
        weight: Callable[[Derivation], N],
        value: Callable[[Derivation], N],
        observer: Callable[[N], N],
        zero: N,
        *,
        height: int | None = None,
    ) -> N:
        """The weighted sum over derivations of an observer of their values.

        This is the observable ``sum_d w(d) h(fold(d))`` computed by its
        definition: the observer is applied to each derivation's value and
        never to an aggregate, so it may be nonlinear.

        Parameters
        ----------
        goal : Item
            The item.
        weight : Callable[[Derivation], N]
            The weight of one node of a derivation; a derivation's weight
            is the product over its nodes.
        value : Callable[[Derivation], N]
            The value of a whole derivation, usually a fold.
        observer : Callable[[N], N]
            Any function of one value.
        zero : N
            The empty sum.
        height : int or None
            The greatest height, as for `derivations`.

        Returns
        -------
        N
            The sum, ``zero`` when the item has no derivation.

        Raises
        ------
        RuleError
            If a derivation has an open hypothesis.
        """
        total = zero
        for derivation in self.derivations(goal, height=height):
            product = weight(derivation)
            stack: list[ProofNode] = list(derivation.premises)
            while stack:
                node = stack.pop()
                if isinstance(node, Hole):
                    raise RuleError("a reference derivation has no open hypothesis")
                product = product * weight(node)
                stack.extend(node.premises)
            total = total + product * observer(value(derivation))
        return total

    def derivations(self, goal: Item, *, height: int | None = None) -> list[Derivation]:
        """Every derivation of an item.

        Parameters
        ----------
        goal : Item
            The item.
        height : int or None
            The greatest height, a restriction of the model that is
            required when the item lies above a cycle.

        Returns
        -------
        list of Derivation
            Every derivation, each once.

        Raises
        ------
        CyclicDerivations
            If the item has infinitely many derivations and no height was
            given.
        """
        if height is None:
            self._refuse_cycles(goal)

        def trees(item: Item, budget: int | None) -> Iterator[Derivation]:
            """The derivations of one item within a height.

            Parameters
            ----------
            item : Item
                The item.
            budget : int or None
                The height left.

            Yields
            ------
            Derivation
                A derivation.
            """
            yield from self._leaves.get(item, ())
            if budget == 0:
                return
            lower = None if budget is None else budget - 1
            for rule, binding, premises in self._instances.get(item, ()):
                branches = [list(trees(premise, lower)) for premise in premises]
                for children in itertools.product(*branches):
                    yield Derivation(
                        constructor=rule.id,
                        item=item,
                        binding=tuple(sorted(binding.items())),
                        premises=tuple(children),
                    )

        return list(trees(goal, height))

    def _refuse_cycles(self, goal: Item) -> None:
        """Raise when an item below the goal derives itself.

        Parameters
        ----------
        goal : Item
            The goal.

        Raises
        ------
        CyclicDerivations
            If there is a cycle.
        """
        state: dict[Item, int] = {}
        stack: list[tuple[Item, Iterator[Item]]] = []

        def successors(item: Item) -> Iterator[Item]:
            """The premises of every instance concluding an item.

            Parameters
            ----------
            item : Item
                The item.

            Yields
            ------
            Item
                A premise.
            """
            for _, _, premises in self._instances.get(item, ()):
                yield from premises

        state[goal] = 1
        stack.append((goal, successors(goal)))
        while stack:
            item, rest = stack[-1]
            for child in rest:
                if state.get(child) == 1:
                    raise CyclicDerivations(
                        "the goal lies above a cycle; give a height"
                    )
                if child not in state:
                    state[child] = 1
                    stack.append((child, successors(child)))
                    break
            else:
                state[item] = 2
                stack.pop()


__all__ = [
    "AFFINE",
    "AxiomOccurrence",
    "AxiomSlot",
    "Blocks",
    "Binding",
    "CARTESIAN",
    "ComputedRuleWeight",
    "ContextStructure",
    "CyclicDerivations",
    "Derivation",
    "Equation",
    "EquationFails",
    "FamilyComponent",
    "Ground",
    "ground_literal",
    "scope_sort",
    "scopes_hold",
    "Hole",
    "HostInterpretation",
    "InterpretationDecl",
    "Item",
    "ItemTable",
    "Judgment",
    "JudgmentDecl",
    "LINEAR",
    "MatchError",
    "UndefinedInstance",
    "instances_defined",
    "ORDERED",
    "OpenDerivation",
    "Operation",
    "Pending",
    "PRESENTATION_PROTOCOL",
    "PRESENTATION_WORK",
    "Premise",
    "PremiseValue",
    "PresentationAnalysis",
    "ProofNode",
    "RELEVANT",
    "ReferenceInterpretation",
    "Rule",
    "RuleError",
    "RuleScope",
    "RulePresentation",
    "Scoped",
    "SideCondition",
    "StructureError",
    "check_derivation",
    "closed_derivation_value",
    "closed_values",
    "check_equation",
    "check_structure",
    "compose_derivations",
    "deferred_judgment_matches",
    "evaluate_index",
    "extend_context",
    "identity_derivation",
    "match_index",
    "miller_parameters",
    "abstraction_indices",
    "abstraction_parameters",
    "abstraction_body",
    "named_conditions",
    "presentation_of",
    "rename_hypotheses",
    "required_structure",
    "settle_pending",
    "substitute_hypotheses",
    "term_derivation",
]
